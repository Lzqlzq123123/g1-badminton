"""Check the saved policy, task and trace files for a local G1 experiment.

This inventory covers data files for the recorded rollout, not environment
binaries, simulator source, training datasets or hardware. Paths are relative
to the workspace. Run in the same directory as g1_reproduce.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def inputs(m):
    """Experiment-specific inputs. Never include training-only labels."""
    c=m['config']
    for k in ('actors','proposal'):
        if c.get(k):
            yield Path(c[k])
    for k in ('pupils','swings','variant_pupils'):
        yield from map(Path,c.get(k) or [])
    if c.get('intent'):
        for name in ('lin_dan.pt','lee_chong_wei.pt'):
            yield Path(c['intent'])/name
    if c.get('source'):
        yield Path(c['source'])/'metrics.json'
    if 'plans' in c:
        for folder in map(Path,c['plans']):
            yield folder/'metrics.json'
            if c.get('pupils'):
                yield folder/'reference.npz'
            elif (folder/'finish.npz').exists():
                data=json.loads((folder/'metrics.json').read_text())
                yield Path(data['original'])/'control.npz'
                yield folder/'finish.npz'
            else:
                yield folder/('control.npz' if (folder/'control.npz').exists() else 'plan.npz')
    else:
        folders=[*c['near'],*c['far']]
        refits=c.get('specialists') or []
        if len(refits)%3:
            raise ValueError('Invalid specialist inputs')
        folders.extend(refits[1::3])
        yield from map(Path,refits[2::3])
        folders.extend(f'{prefix}_{hand}' for prefix in c.get('variants') or []
                       for hand in ('left','right'))
        if c.get('service'):
            folders.append(m['service']['folder'])
        for folder in map(Path,folders):
            yield folder/'metrics.json'
            yield folder/'control.npz'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def inventory(workspace,results,items,*,require_audit=False):
    files={}
    groups={}
    for key,name in items.items():
        folder=results/name
        paths=[folder/'metrics.json',folder/'pair.npz']
        wrist=folder.with_name(folder.name+'_wrist.json')
        if wrist.is_file():
            paths.append(wrist)
        paths.extend(inputs(json.loads(paths[0].read_text())))
        audit=folder.with_name(folder.name+'_audit')
        if not audit.is_dir() and folder.parent.name.startswith('game'):
            audit=folder.parent.with_name('score'+folder.parent.name[4:])/folder.name
        if require_audit or audit.is_dir():
            paths.extend((audit/'metrics.json',audit/'samples.npz'))
        group=set()
        for path in paths:
            path.resolve().relative_to(workspace.resolve())
            ref=str(Path(os.path.abspath(path)).relative_to(workspace.resolve()))
            if ref not in files:
                files[ref]=dict(bytes=path.stat().st_size,sha256=digest(path))
            group.add(ref)
        groups[key]=sorted(group)
    return dict(format=1,files=files,items=groups)


def verify(workspace,index,item=None):
    paths=index['items'][item] if item is not None else index['files']
    bad=[]
    for name in paths:
        path=workspace/name
        spec=index['files'][name]
        try:
            path.resolve().relative_to(workspace.resolve())
            if path.stat().st_size==spec['bytes'] and digest(path)==spec['sha256']:
                continue
        except (OSError,ValueError):
            pass
        bad.append(name)
    return bad


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--item')
    parser.add_argument('--build',type=Path,help='Build from a local TSV index')
    parser.add_argument('--results',type=Path)
    args=parser.parse_args()
    if args.build:
        if not args.results or args.item:
            parser.error('Use --build with --results and without --item')
        with args.build.open(encoding='utf-8-sig') as f:
            data=csv.reader(f,delimiter='\t')
            next(data)
            rows=[row[:2] for row in data]
        if not rows or len(dict(rows))!=len(rows):
            parser.error('The index is empty or has duplicate keys')
        info=inventory(args.workspace,args.results,dict(rows),require_audit=True)
        tmp=args.manifest.with_suffix('.tmp')
        tmp.write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
        tmp.replace(args.manifest)
        print(len(rows),'回合，归档校验文件数',len(info['files']))
        return
    info=json.loads(args.manifest.read_text())
    if args.item is not None and args.item not in info['items']:
        parser.error('未知回合编号')
    bad=verify(args.workspace,info,args.item)
    if bad:
        for path in bad:
            print('文件缺失或内容变化',path)
        raise SystemExit(1)
    print('SHA-256 校验通过，文件数',len(info['files'] if args.item is None else info['items'][args.item]))


if __name__=='__main__':
    main()
