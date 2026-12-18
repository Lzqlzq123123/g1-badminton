// Native numerical kernels for G1 contact-aware motion fitting.
// All point loads in this file are inverse-dynamics decision variables only.
// The independent controller uses the original model and only actuator inputs.
#include <mujoco/mujoco.h>
#include <Eigen/Dense>
#include <omp.h>
#include <cmath>
#include <memory>
#include <vector>

namespace {
using Eigen::Map;
using D = Eigen::MatrixXd;
using V = Eigen::VectorXd;
using R3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix<double,3,3,Eigen::RowMajor>;
using Rows = Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
using J3 = Eigen::Matrix<double,3,35,Eigen::RowMajor>;
using Data = std::unique_ptr<mjData,decltype(&mj_deleteData)>;
constexpr int NV=35, NQ=36, NF=24, NZ=3*NV+NF;
constexpr int starts[2]={6,12};
constexpr double foot[4][3]={
    {-.047,-.013,-.035},{-.047,.013,-.035},{.116,-.018,-.035},{.116,.018,-.035}};

struct Pad {
    R3 x;
    J3 J, W;
    int body;
    void setup(const mjModel* m,const mjData* d,int i) {
        body=starts[i/4]+1;
        x = Map<const R3>(d->xpos+3*body) +
            Map<const Mat3>(d->xmat+9*body)*Map<const R3>(foot[i%4]);
        mj_jac(m,d,J.data(),W.data(),x.data(),body);
    }
    // For a hinge i upstream of j, dJ_i/dq_j is w_i cross J_j.
    // Free joint rotation increments use local axes, so the order in
    // the 3x3 floating-base block is reversed.
    void add_gradient(D& g,const R3& f) const {
        for (int i=3;i<body+5;i++) {
            if (i>=6 && i<body-1) continue;
            const R3 n=f.cross(W.col(i));
            for (int j=i;j<body+5;j++) {
                if (j>=6 && j<body-1) continue;
                double a=n.dot(J.col(j));
                if (i==j) {
                    g(i,i)-=a;
                } else if (j<6) {
                    g(j,i)-=a;
                    g(i,j)-=f.cross(W.col(j)).dot(J.col(i));
                } else {
                    g(i,j)-=a;
                    g(j,i)-=a;
                }
            }
        }
    }
};

void inverse(const mjModel* m,mjData* d,const double* q,const double* v,
             const double* a,const double* forces,Pad* pads,V& tau,D& grad,bool diff) {
    mju_copy(d->qpos,q,NQ);
    mju_copy(d->qvel,v,NV);
    mju_copy(d->qacc,a,NV);
    if(diff) {
        // The transposed FD outputs go directly into column-major matrices.
        D position(NV,NV),velocity(NV,NV);
        mjd_inverseFD(m,d,2e-7,false,position.data(),velocity.data(),nullptr,
                      nullptr,nullptr,nullptr,nullptr);
        grad.leftCols(NV)=position;
        grad.middleCols(NV,NV)=velocity;
    }
    mj_inverse(m,d);
    tau = Map<V>(d->qfrc_inverse,NV);
    if(diff) {
        Rows M(NV,NV);
        mj_fullM(m,d,M.data());
        grad.middleCols(2*NV,NV)=M;
    }
    for (int i=0;i<8;i++) {
        auto& pad=pads[i];
        pad.setup(m,d,i);
        const R3 f=Map<const R3>(forces+3*i);
        tau.noalias()-=pad.J.transpose()*f;
        if(diff) pad.add_gradient(grad,f);
    }
}
}  // namespace

extern "C" void g1_inverse(const mjModel* m,const double* q,const double* v,
                           const double* a,const double* f,double* value,double* jac) {
    Data d(mj_makeData(m),mj_deleteData);
    Pad pad[8];
    V tau(NV);
    D grad(NV,3*NV);
    inverse(m,d.get(),q,v,a,f,pad,tau,grad,true);
    Map<V>(value,NV)=tau;
    Map<Rows>(jac,NV,3*NV)=grad;
}

namespace {
// Each knot contributes a block on the preceding, current and following
// poses. Contact load variables are local and go through a Schur complement.
struct Factor {
    D H, back;
    V g, ff;
    Factor() : H(),back(),g(),ff() {}
};

enum Term {
    POSE, RATE, ACCEL, RANGE, COM, ANGULAR, TORQUE, CONTROL, FLOOR,
    TOUCH, SLIP, FRICTION, PRESSURE, SELF, STRIKE, FACE, SWING, COUNT
};

struct Residual {
    const bool diff;
    double* stats;
    D jac;
    V y;
    int n=0;
    explicit Residual(bool linear,double* terms) :
        diff(linear),stats(terms),jac(linear?520:0,NZ),y(520) {
        mju_zero(stats,COUNT);
        if (diff) jac.setZero();
    }
    template<typename T>
    void add(int term,const Eigen::MatrixBase<T>& value,double scale) {
        const int k=value.size();
        const double inv=1./scale;
        if(n+k>520) throw std::runtime_error("Too many G1 fit terms");
        y.segment(n,k)=value*inv;
        stats[term]+=y.segment(n,k).squaredNorm();
        if (diff) jac.middleRows(n,k)*=inv;
        n+=k;
    }
    void scalar(int term,double value,double scale) {
        add(term,Eigen::Matrix<double,1,1>(value),scale);
    }
    void point_limit(int term,int idx,double diffpos,double width) {
        if (diffpos==0.) return;
        if(diff) jac(n,idx)=1.;
        scalar(term,diffpos,width);
    }
    void finish(Factor& store,const D& local,double lm) {
        auto x=jac.topRows(n);
        D J(n,NZ);
        // Conversion of partials with respect to pose, velocity and acceleration
        // to those with respect to the three adjacent poses.
        J.leftCols(3*NV).noalias()=x.leftCols(3*NV)*local;
        J.rightCols(NF)=x.rightCols(NF);
        D H=D::Zero(NZ,NZ);
        H.selfadjointView<Eigen::Lower>().rankUpdate(J.transpose());
        H.triangularView<Eigen::StrictlyUpper>()=H.transpose();
        V g=J.transpose()*y.head(n);
        H.bottomRightCorner(NF,NF).diagonal().array()+=(1.+lm)/90000.;
        Eigen::LLT<D> solve(H.bottomRightCorner(NF,NF));
        store.back=solve.solve(H.bottomLeftCorner(NF,3*NV));
        store.ff=solve.solve(g.tail(NF));
        store.H=H.topLeftCorner(3*NV,3*NV);
        store.H.noalias()-=H.topRightCorner(3*NV,NF)*store.back;
        store.g=g.head(3*NV);
        store.g.noalias()-=H.topRightCorner(3*NV,NF)*store.ff;
    }
};

inline double excess(double a,double lo,double hi) {
    return a-std::clamp(a,lo,hi);
}

Mat3 skew(const R3& x) {
    Mat3 S;
    S<<0,-x.z(),x.y(),x.z(),0,-x.x(),-x.y(),x.x(),0;
    return S;
}

void difference(const mjModel* m,const double* q0,const double* q1,double dt,
                V& v,D& deriv,bool diff) {
    mj_differentiatePos(m,v.data(),dt,q0,q1);
    if(!diff) return;
    deriv=D::Zero(NV,2*NV);
    deriv.leftCols(NV).diagonal().setConstant(-1./dt);
    deriv.rightCols(NV).diagonal().setConstant(1./dt);
    Mat3 j1,j0;
    mjd_subQuat(q1+3,q0+3,j1.data(),j0.data());
    deriv.block<3,3>(3,3)=j0/dt;
    deriv.block<3,3>(3,NV+3)=j1/dt;
}

void kinematics(const mjModel* m,int k,int count,const double* times,const double* q,
                V& v,V& a,D& jac,bool diff) {
    double ha=k==0 ? .01 : times[k]-times[k-1];
    double hb=k+1==count ? .01 : times[k+1]-times[k];
    V left=V::Zero(NV),right=V::Zero(NV);
    D Jl,Jr;
    if(k>0) difference(m,q-NQ,q,ha,left,Jl,diff);
    if(k+1<count) difference(m,q,q+NQ,hb,right,Jr,diff);
    double wa=k==0?0.:(k+1==count?1.:hb/(ha+hb));
    double wb=1.-wa;
    double c=k>0 && k+1<count? 2./(ha+hb):0.;
    v=wa*left+wb*right;
    a=c*(right-left);
    if(diff) {
        jac=D::Zero(3*NV,3*NV);
        jac.block(0,NV,NV,NV).setIdentity();
        if(k>0) {
            jac.block(NV,0,NV,2*NV)+=wa*Jl;
            jac.block(2*NV,0,NV,2*NV)-=c*Jl;
        }
        if(k+1<count) {
            jac.block(NV,NV,NV,2*NV)+=wb*Jr;
            jac.block(2*NV,NV,NV,2*NV)+=c*Jr;
        }
    }
}

// Derivative of the point's linear velocity with respect to configuration.
// For articulated axes this agrees with Jdot except for the Lie bracket
// of the free joint's local angular coordinates.
J3 velocity_derivative(const mjModel* m,mjData* d,int body,const R3& pt,const J3& J) {
    J3 jdot;
    mj_jacDot(m,d,jdot.data(),nullptr,pt.data(),body);
    jdot.middleCols<3>(3)-=J.middleCols<3>(3)*skew(Map<const R3>(d->qvel+3));
    return jdot;
}

constexpr double speeds[29]={
    32.,20.,32.,20.,37.,37.,32.,20.,32.,20.,37.,37.,32.,37.,37.,
    37.,37.,37.,37.,37.,22.,22.,37.,37.,37.,37.,37.,22.,22.
};

double trust(int i) {
    if(i<3) return i==2?.045:.105;
    if(i<6) return .15;
    if(i<21) return .21;
    return .32;
}

void regularization(const mjModel* m,const double* q,const double* target,
                    const double* desired,const V& v,const V& a,Residual& r,double stage,
                    double stride) {
    V delta(NV);
    mj_differentiatePos(m,delta.data(),1.,target,q);
    // Weight velocity and court position together in the fast phases.
    // These factors depend only on the reference so the analytical
    // Jacobian stays exact for the horizontal translation coordinates.
    const double run=stride*std::clamp((std::hypot(desired[0],desired[1])-.75)/1.75,0.,1.);
    for(int i=0;i<NV;i++) {
        double width=i<3?(i==2?.083:.19):(i<6?.24:(i<18?.39:(i<21?.25:.47)));
        if(i<2 && stride>0.) width/=1.+.24*stride+.69*run;
        if(r.diff) r.jac(r.n,i)=1.;
        r.scalar(POSE,delta[i],width);
        double dv=i<3?1.8:(i<6?5.2:(i<21?9.5:12.));
        if(i<2 && stride>0.) dv/=1.+.25*stride+1.08*run;
        if(r.diff) r.jac(r.n,i+NV)=1.;
        r.scalar(RATE,v[i]-desired[i],dv);
        double da=i<3?(i==2?25.:18.):(i<6?82.:(i<21?193.:355.));
        if(r.diff) r.jac(r.n,i+2*NV)=1.;
        r.scalar(ACCEL,a[i],da);
        if(i>=6) {
            const double lim=speeds[i-6]*.93;
            auto* range=m->jnt_range+2*(i-5);
            r.point_limit(RANGE,i,excess(q[i+1],range[0]+.015,range[1]-.015),.006/stage);
            r.point_limit(RANGE,NV+i,excess(v[i],-lim,lim),.68/stage);
        }
    }
}

// Match the measured 2-D joint centres from the wide match camera. The
// constant anthropometric mapping is identical to Rig.human. No link is
// actually lengthened. Work in joint order to skip the attached racket.
void project_pose(const mjModel* m,mjData* d,Residual& r,const double* camera,
                  const double* landmarks,double strength,bool relative=false) {
    constexpr int ids[12]={17,24,19,26,22,29,2,8,4,10,6,12};
    constexpr double width[6]={9.,11.,13.,8.,8.5,9.};
    constexpr double height=1.255;
    const Map<const Eigen::Matrix<double,3,4,Eigen::RowMajor>> C(camera);
    const R3 root=Map<R3>(d->qpos);
    R3 pos[12],human[12];
    J3 J[12],body[12];
    double error[12][2],confidence[12]={};
    Eigen::Matrix<double,24,NV,Eigen::RowMajor> pixel_jac;
    for(int i=0;i<12;i++) {
        const int link=m->jnt_bodyid[ids[i]];
        pos[i]=Map<R3>(d->xpos+3*link);
        if(r.diff) mj_jac(m,d,J[i].data(),nullptr,pos[i].data(),link);
        if(i<2 || i>=6) {
            human[i]=height*pos[i];
            human[i].head<2>()-=(height-1.)*root.head<2>();
            if(r.diff) {
                body[i]=height*J[i];
                body[i](0,0)-=height-1.;
                body[i](1,1)-=height-1.;
            }
        } else {
            double ratio=i<4?1.57:1.40;
            human[i]=human[i-2]+ratio*(pos[i]-pos[i-2]);
            if(r.diff) body[i]=body[i-2]+ratio*(J[i]-J[i-2]);
        }
        const double weight=landmarks[3*i+2];
        if(weight<=0.) continue;
        const R3 uv=C.leftCols<3>()*human[i]+C.col(3);
        if(std::abs(uv.z())<1.e-8) continue;
        confidence[i]=weight;
        for(int j=0;j<2;j++) {
            double pix=uv[j]/uv.z();
            double residual=pix-landmarks[3*i+j];
            if(relative) {
                error[i][j]=residual;
                if(r.diff)
                    pixel_jac.row(i*2+j)=
                        (C.row(j).head<3>()-pix*C.row(2).head<3>())*body[i]/uv.z();
                continue;
            }
            double z=residual/19.;
            if(r.diff)
                r.jac.row(r.n).head(NV)=
                    (C.row(j).head<3>()-pix*C.row(2).head<3>())*body[i]/
                    (uv.z()*std::sqrt(1.+z*z));
            r.scalar(POSE,19.*std::asinh(z),width[i/2]/(weight*strength));
        }
    }
    if(!relative) return;
    // Regress *vectors* in image space. Shared tracking offsets cancel out,
    // leaving limb direction, foreshortening, trunk lean and stance width.
    constexpr int pairs[][2]={{0,2},{1,3},{2,4},{3,5},{6,8},{7,9},
                              {8,10},{9,11},{0,6},{1,7},{0,1},{10,11}};
    for(auto& pair:pairs) {
        const int a=pair[0],b=pair[1];
        const double weight=std::min(confidence[a],confidence[b]);
        if(weight<=0.) continue;
        for(int j=0;j<2;j++) {
            const double z=(error[a][j]-error[b][j])/12.;
            if(r.diff)
                r.jac.row(r.n).head(NV)=(pixel_jac.row(2*a+j)-pixel_jac.row(2*b+j))/
                                            std::sqrt(1.+z*z);
            r.scalar(POSE,12.*std::asinh(z),6./(weight*strength));
        }
    }
}

void dynamics(const V& tau,const D& grad,const Pad* pads,const double* maxload,
              Residual& r,double stage) {
    for(int i=0;i<NV;i++) {
        double sigma=i<3?3.4:(i<6?.85:0.);
        int term=i<3?COM:ANGULAR;
        auto row=[&](){
            if(!r.diff) return;
            r.jac.row(r.n).head(3*NV)=grad.row(i);
            if(i<18)
                for (int j=0;j<8;j++)
                    r.jac.block<1,3>(r.n,3*NV+3*j)=-pads[j].J.col(i).transpose();
        };
        row();
        if(i<6) {
            r.scalar(term,tau[i],sigma/stage);
        } else {
            double top=maxload[i-6];
            r.scalar(CONTROL,tau[i],top*1.95);
            const double diff=excess(tau[i],-.80*top,.80*top);
            if(diff!=0.) {
                row();
                r.scalar(TORQUE,diff,.037*top/stage);
            }
        }
    }
}

void landing(const mjModel* m,mjData* d,const Pad* pads,const V& v,const double* f,
             const double* stance,Residual& r,double stage,double release,double drive=0.) {
    for(int leg=0;leg<2;leg++) {
        bool on=stance[leg]>.5;
        const int startpad=leg*4;
        if(on) {
            double total=0.;
            for(int j=startpad;j<startpad+4;j++) total+=f[3*j+2];
            if(stance[leg]>2.) {
                if(r.diff) {
                    for(int j=startpad;j<startpad+4;j++) r.jac(r.n,3*NV+3*j+2)=1.;
                }
                r.scalar(PRESSURE,total-stance[leg],126./(1.+.63*drive));
                // In a requested two-foot launch, discourage unloading either
                // support before lift-off. This residual adjusts the inverse
                // warm start only. No prescribed loads reach the simulator.
                if(drive>0.) {
                    const int other=4-startpad;
                    double margin=.70*total;
                    for(int j=other;j<other+4;j++) margin-=.30*f[3*j+2];
                    if(margin<0.) {
                        if(r.diff) for(int j=0;j<4;j++) {
                            r.jac(r.n,3*NV+3*(startpad+j)+2)=.70;
                            r.jac(r.n,3*NV+3*(other+j)+2)=-.30;
                        }
                        r.scalar(PRESSURE,margin,60./drive);
                    }
                }
            }
            double overflow=excess(total,68./(1.+release),930.);
            if(overflow!=0.) {
                if(r.diff) {
                    for(int j=startpad;j<startpad+4;j++) r.jac(r.n,3*NV+3*j+2)=1.;
                }
                r.scalar(PRESSURE,overflow,36./std::sqrt(stage));
            }
            // Penalize pivoting on a single vertex throughout a sustained
            // support. A thin margin still permits heel and toe transitions.
            for(int j=startpad;j<startpad+4;j++) {
                if(r.diff) r.jac.row(r.n).head(NV)=pads[j].J.row(2);
                r.scalar(TOUCH,pads[j].x.z()+.0007,.0105*(1.+.65*release));
            }
        }
        for(int j=startpad;j<startpad+4;j++) {
            int start=3*NV+j*3;
            R3 load=Map<const R3>(f+3*j);
            const auto& p=pads[j];
            // The pressure is unilateral, with four inscribed friction facets.
            if(r.diff) r.jac.block<3,3>(r.n,start).setIdentity();
            r.add(PRESSURE,load,on?295.:.14/stage);
            if(release>0.) {
                // An unloaded pad still experiences real floor friction when
                // dragging across the ground. Lift fast pads into the swing
                // phase, preserving a soft tolerance for slow rolling motion.
                auto vel=(p.J.topRows<2>()*v).eval();
                const double b=.62*.62;
                const double a=vel.squaredNorm();
                const double gap=p.x.z()+.00155-.016*a/(a+b);
                if(gap<0.) {
                    if(r.diff) {
                        auto Jx=velocity_derivative(m,d,p.body,p.x,p.J);
                        auto slope=(.032*b/((a+b)*(a+b))*vel.transpose()).eval();
                        r.jac.row(r.n).head(NV)=p.J.row(2)-slope*Jx.topRows<2>();
                        r.jac.block<1,NV>(r.n,NV)=-slope*p.J.topRows<2>();
                    }
                    r.scalar(SLIP,gap,.0035/(release*std::sqrt(stage)));
                }
            }
            if(!on) continue;
            r.point_limit(FRICTION,start+2,std::min(0.,load.z()),2.2/stage);
            for (double sx : {-1.,1.})
                for(double sy : {-1.,1.}) {
                    R3 u(sx,sy,-.56);
                    double w=u.dot(load);
                    if(w>0.) {
                        if(r.diff) r.jac.block<1,3>(r.n,start)=u.transpose();
                        r.scalar(FRICTION,w,3.25/stage);
                    }
                }
            // Soft complementarity permits rolling onto the toe. The force
            // variables cannot be injected into a forward simulation.
            double strength=load.z()/105.;
            double h=p.x.z()+.0007;
            if(r.diff) {
                r.jac.row(r.n).head(NV)=strength*p.J.row(2);
                r.jac(r.n,start+2)=h/105.;
            }
            r.scalar(TOUCH,h*strength,.00215/stage);
            const R3 speed=p.J*v;
            if(r.diff) {
                auto Jx=velocity_derivative(m,d,p.body,p.x,p.J);
                r.jac.block<2,NV>(r.n,0)=strength*Jx.topRows<2>();
                r.jac.block<2,NV>(r.n,NV)=strength*p.J.topRows<2>();
                r.jac.block<2,1>(r.n,start+2)=speed.head<2>()/105.;
            }
            r.add(SLIP,strength*speed.head<2>(),.108/std::sqrt(stage));
        }
        // Check the true lowest capsule tip, including toe and heel overhang.
        double z=1.e6;
        R3 pt=R3::Zero();
        const int b=starts[leg]+1;
        for(int j=m->body_geomadr[b];j<m->body_geomadr[b]+m->body_geomnum[b];j++) {
            if(m->geom_type[j]!=mjGEOM_CAPSULE) continue;
            R3 end=Map<R3>(d->geom_xpos+3*j)-
                std::copysign(m->geom_size[j*3+1],d->geom_xmat[9*j+8])*
                Map<Mat3>(d->geom_xmat+9*j).col(2);
            double gap=end.z()-m->geom_size[3*j];
            if(gap<z) {z=gap;pt=end;}
        }
        J3 J;
        if(r.diff) mj_jac(m,d,J.data(),nullptr,pt.data(),b);
        if(z<-.0019) {
            if(r.diff) r.jac.row(r.n).head(NV)=J.row(2);
            r.scalar(FLOOR,z+.0019,.00085/stage);
        }
        if(on || z<.012) {
            if(r.diff) r.jac.row(r.n).head(NV)=J.row(2);
            r.scalar(TOUCH,on?z+.0008:z-.012,on?.0035*(1.+1.25*release):.012);
        }
    }
}

void avoidance(const mjModel* collision,mjData* d,Residual& r,double stage,int site) {
    mj_collision(collision,d);
    for(int k=0;k<d->ncon && r.n<480;k++) {
        auto& c=d->contact[k];
        if(c.geom[0]<0 || c.geom[1]<0) continue;
        int a=collision->geom_bodyid[c.geom[0]],b=collision->geom_bodyid[c.geom[1]];
        // Attaching the racket to the left wrist changes the body order.
        const int grip=collision->site_bodyid[site];
        bool racket=(a==grip || b==grip);
        double margin=racket?.061:.018;
        if(c.dist>=margin) continue;
        if (a==0 || b==0) {
            if(a==7||a==13||b==7||b==13) continue;
        }
        if(r.diff) {
            J3 A,B;
            mj_jac(collision,d,A.data(),nullptr,c.pos,a);
            mj_jac(collision,d,B.data(),nullptr,c.pos,b);
            r.jac.row(r.n).head(NV).noalias()=Map<R3>(c.frame).transpose()*(B-A);
        }
        r.scalar(SELF,c.dist-margin,(racket?.015:.006)/std::sqrt(stage));
        if(c.dist<.003) {
            if(r.diff) r.jac.row(r.n)=r.jac.row(r.n-1)*((racket?.015:.006)/std::sqrt(stage));
            r.scalar(SELF,c.dist-.003,.0013/stage);
        }
    }
}

void swing(const mjModel* m,mjData* d,int site,const V& v,const double* target,
           Residual& r,double stage) {
    if(target[0]==0.) return;
    const R3 center=Map<R3>(d->site_xpos+3*site);
    const R3 n=Map<Mat3>(d->site_xmat+9*site).col(2)*target[0];
    const R3 goal=Map<const R3>(target+1);
    const R3 normal=Map<const R3>(target+4);
    J3 J,W;
    mj_jacSite(m,d,J.data(),W.data(),site);
    if(r.diff) r.jac.block<3,NV>(r.n,0)=J-.017*skew(n)*W;
    r.add(STRIKE,center+.017*n-goal,.004/stage);
    if(r.diff) r.jac.block<3,NV>(r.n,0)=-skew(n)*W;
    r.add(FACE,n-normal,.004/stage);
    if(r.diff) {
        r.jac.row(r.n).head(NV).noalias()=normal.transpose()*
            velocity_derivative(m,d,m->site_bodyid[site],center,J);
        r.jac.block<1,NV>(r.n,NV).noalias()=normal.transpose()*J;
    }
    r.scalar(SWING,normal.dot(J*v)-target[7],.104/stage);
}

// Block Cholesky factorization on the 5-diagonal pose system.
int solve(std::vector<Factor>& nodes,double lm,double* dq,double* df) {
    const int n=nodes.size();
    const D eye=D::Identity(NV,NV);
    std::vector<D> one(n),two(n),inv(n);
    std::vector<V> y(n);
    for(int k=0;k<n;k++) {
        auto& node=nodes[k];
        D H=node.H.block(NV,NV,NV,NV);
        V g=node.g.segment(NV,NV);
        if(k>0) {
            H+=nodes[k-1].H.bottomRightCorner(NV,NV);
            g+=nodes[k-1].g.tail(NV);
        }
        if(k<n-1) {
            H+=nodes[k+1].H.topLeftCorner(NV,NV);
            g+=nodes[k+1].g.head(NV);
        }
        for(int i=0;i<NV;i++) H(i,i)+=lm/std::pow(trust(i),2);
        if(k>1) {
            two[k]=nodes[k-1].H.bottomLeftCorner(NV,NV)*inv[k-2].transpose();
            H.noalias()-=two[k]*two[k].transpose();
            g.noalias()-=two[k]*y[k-2];
        }
        if(k>0) {
            D L=node.H.block(NV,0,NV,NV)+nodes[k-1].H.block(2*NV,NV,NV,NV);
            if(k>1) L.noalias()-=two[k]*one[k-1].transpose();
            one[k].noalias()=L*inv[k-1].transpose();
            H.noalias()-=one[k]*one[k].transpose();
            g.noalias()-=one[k]*y[k-1];
        }
        Eigen::LLT<D> llt(H);
        if(llt.info()!=Eigen::Success) return k+1;
        inv[k]=llt.matrixL().solve(eye);
        y[k].noalias()=inv[k]*g;
    }
    for(int k=n-1;k>=0;k--) {
        if(k+1<n) y[k].noalias()+=one[k+1].transpose()*Map<V>(dq+(k+1)*NV,NV);
        if(k+2<n) y[k].noalias()+=two[k+2].transpose()*Map<V>(dq+(k+2)*NV,NV);
        Map<V>(dq+k*NV,NV).noalias()=-inv[k].transpose()*y[k];
    }
    for(int k=0;k<n;k++) {
        V ds=V::Zero(3*NV);
        if(k>0) ds.head(NV)=Map<V>(dq+NV*(k-1),NV);
        ds.segment(NV,NV)=Map<V>(dq+NV*k,NV);
        if(k+1<n) ds.tail(NV)=Map<V>(dq+NV*(k+1),NV);
        Map<V>(df+NF*k,NF)=-nodes[k].ff-nodes[k].back*ds;
    }
    return 0;
}
}  // namespace

extern "C" int g1_evaluate_step(const mjModel* m,const mjModel* collision,int n,int workers,int site,
        const double* maximum,const double* times,const double* q,const double* f,const double* target,
        const double* desired,const double* stance,const double* hits,double stage,double lm,
        double* cost,double* tau,double* v,double* a,double* dq,double* df,int diff,double release,
        int pinned,int terminal,const double* camera,const double* landmarks,double visual,double stride,
        const double* drive,const double* clearance) {
    std::vector<Factor> nodes(n);
    #pragma omp parallel num_threads(workers)
    {
        Data d(mj_makeData(m),mj_deleteData);
        Pad pads[8];
        V vel(NV),acc(NV),load(NV);
        D jac,grad(NV,3*NV);
        #pragma omp for schedule(dynamic,12)
        for(int k=0;k<n;k++) {
            Residual r(diff,cost+k*COUNT);
            const auto* pos=q+k*NQ;
            kinematics(m,k,n,times,pos,vel,acc,jac,diff);
            regularization(m,pos,target+k*NQ,desired+k*NV,vel,acc,r,stage,stride);
            inverse(m,d.get(),pos,vel.data(),acc.data(),f+k*NF,pads,load,grad,diff);
            if(visual>0.) project_pose(m,d.get(),r,camera,landmarks+36*k,visual);
            if(k>0 && k+1<n) dynamics(load,grad,pads,maximum,r,stage);
            landing(m,d.get(),pads,vel,f+k*NF,stance+2*k,r,stage,release,drive?drive[k]:0.);
            // A unilateral swing-foot target in the inverse fit. Keep heel
            // and toe pads above the floor without penalising a higher swing.
            if(clearance) for(int leg=0;leg<2;leg++) {
                const double z=clearance[2*k+leg];
                if(z<=0.) continue;
                for(int j=leg*4;j<leg*4+4;j++) {
                    const double gap=pads[j].x.z()-z;
                    if(gap>=0.) continue;
                    if(diff) r.jac.row(r.n).head(NV)=pads[j].J.row(2);
                    r.scalar(SLIP,gap,.019);
                }
            }
            avoidance(collision,d.get(),r,stage,site);
            swing(m,d.get(),site,vel,hits+8*k,r,stage);
            // Thin strings can cross an entire limb between two 100 Hz knots.
            // Check the swept arc as well as both endpoints, with the same
            // gradient convention used by the rest of the optimizer.
            if(k+1<n) {
                const double h=(times[k+1]-times[k])*.5;
                const V inc=vel+(.5*h)*acc;
                mj_integratePos(m,d->qpos,inc.data(),h);
                mj_fwdPosition(m,d.get());
                int lo=r.n;
                avoidance(collision,d.get(),r,stage,site);
                if(diff && r.n>lo) {
                    r.jac.block(lo,NV,r.n-lo,NV)=h*r.jac.block(lo,0,r.n-lo,NV);
                    r.jac.block(lo,2*NV,r.n-lo,NV)=.5*h*h*r.jac.block(lo,0,r.n-lo,NV);
                }
            }
            Map<V>(v+k*NV,NV)=vel;
            Map<V>(a+k*NV,NV)=acc;
            Map<V>(tau+k*NV,NV)=load;
            if(diff) {
                r.finish(nodes[k],jac,lm);
                // In a partial re-fit the state and its finite difference
                // neighbours on the committed side must not be optimized.
                if(k<pinned || k>=n-terminal)
                    nodes[k].H.block(NV,NV,NV,NV).diagonal().array()+=1.e18;
            }
        }
    }
    if(diff) return solve(nodes,lm,dq,df);
    return 0;
}

extern "C" int g1_evaluate_drive(const mjModel* m,const mjModel* collision,int n,int workers,int site,
        const double* maximum,const double* times,const double* q,const double* f,const double* target,
        const double* desired,const double* stance,const double* hits,double stage,double lm,
        double* cost,double* tau,double* v,double* a,double* dq,double* df,int diff,double release,
        int pinned,int terminal,const double* camera,const double* landmarks,double visual,double stride,
        const double* drive) {
    return g1_evaluate_step(m,collision,n,workers,site,maximum,times,q,f,target,desired,stance,
        hits,stage,lm,cost,tau,v,a,dq,df,diff,release,pinned,terminal,camera,landmarks,visual,stride,drive,nullptr);
}

extern "C" int g1_evaluate_stride(const mjModel* m,const mjModel* collision,int n,int workers,int site,
        const double* maximum,const double* times,const double* q,const double* f,const double* target,
        const double* desired,const double* stance,const double* hits,double stage,double lm,
        double* cost,double* tau,double* v,double* a,double* dq,double* df,int diff,double release,
        int pinned,int terminal,const double* camera,const double* landmarks,double visual,double stride) {
    return g1_evaluate_drive(m,collision,n,workers,site,maximum,times,q,f,target,desired,stance,
        hits,stage,lm,cost,tau,v,a,dq,df,diff,release,pinned,terminal,camera,landmarks,visual,stride,nullptr);
}

extern "C" int g1_evaluate(const mjModel* m,const mjModel* collision,int n,int workers,int site,
        const double* maximum,const double* times,const double* q,const double* f,const double* target,
        const double* desired,const double* stance,const double* hits,double stage,double lm,
        double* cost,double* tau,double* v,double* a,double* dq,double* df,int diff,double release,
        int pinned,int terminal,const double* camera,const double* landmarks,double visual) {
    return g1_evaluate_stride(m,collision,n,workers,site,maximum,times,q,f,target,desired,
        stance,hits,stage,lm,cost,tau,v,a,dq,df,diff,release,pinned,terminal,camera,landmarks,visual,0.);
}

extern "C" void g1_advance(const mjModel* m,int n,double alpha,double* q,const double* dq) {
    for(int k=0;k<n;k++) mj_integratePos(m,q+k*NQ,dq+k*NV,alpha);
}


// Time-varying LQR around a contact plan. The compliant linearization is used
// only for feedback gains. The forward rollout uses unmodified MuJoCo dynamics.
namespace {
struct Dynamics {
    D AB, penalty;
};

void linearize(const mjModel* m,mjData* d,const double* q,const double* v,
               const double* a,const double* f,const double* hit,double h,int site,
               const double* motor,const double* par,Dynamics& out) {
    constexpr int nx=70, nu=29;
    constexpr int nc=nx+nu;
    const auto* kp=motor;
    const auto* kd=motor+nu;
    const auto* lim=motor+2*nu;
    const double knob=par[0],omega=par[1],compliance=par[2],loadcost=par[3];
    const double pos=par[4],vel=par[5],racket=par[6],stick=par[7];
    V tau(NV);
    D grad(NV,3*NV);
    Pad pads[8];
    inverse(m,d,q,v,a,f,pads,tau,grad,true);
    D M=grad.rightCols(NV);
    D rhs=D::Zero(NV,nc);
    rhs.leftCols(nx)=-grad.leftCols(nx);
    rhs.bottomRightCorner(nu,nu).setIdentity();
    for(int i=0;i<nu;i++) {
        rhs(i+6,i+6)-=kp[i];
        rhs(i+6,i+6+NV)-=kd[i];
    }
    // Soft stance constraints allow the sole to rotate about the edge of
    // its support polygon as load transfers from the heel to the toe.
    int count=0;
    for(int i=0;i<8;i++) if(f[i*3+2]>2.) count+=3;
    D J(count,NV), contact=D::Zero(count,nc);
    V reg(count),press(count);
    int row=0;
    for(int i=0;i<8;i++) {
        const auto& pad=pads[i];
        double normal=f[3*i+2];
        if(normal<=2.) continue;
        J.middleRows<3>(row)=pad.J;
        J3 derivative=velocity_derivative(m,d,pad.body,pad.x,pad.J);
        contact.block<3,NV>(row,0)=-2.*omega*derivative;
        contact.block<3,NV>(row,NV)=-2.*omega*pad.J;
        contact.block<2,NV>(row,0)-=stick*omega*omega*pad.J.topRows<2>();
        contact.block<1,NV>(row+2,0)-=omega*omega*pad.J.row(2);
        double c=compliance*std::clamp(74./normal,.45,40.);
        reg.segment<3>(row)=R3(2.*c,2.*c,c);
        press.segment<3>(row)=R3(1.,1.,.67)*(loadcost/(72.+.35*normal));
        row+=3;
    }
    Eigen::LLT<D> mass(M);
    D acc=mass.solve(rhs);
    D L=D::Zero(nc,nc);
    if(count) {
        D B=mass.solve(J.transpose());
        D cone=J*B;
        cone.diagonal()+=reg;
        D df=cone.llt().solve(contact-J*acc);
        acc.noalias()+=B*df;
        if(loadcost>0.) {
            df=press.asDiagonal()*df;
            L.noalias()+=df.transpose()*df;
        }
    }
    D rate=D::Zero(nx,nc);
    rate.block(0,NV,NV,NV).setIdentity();
    rate.block<3,3>(3,3)=-skew(Map<const R3>(v+3));
    rate.bottomRows(NV)=acc;
    const D E=D::Identity(nx,nc);
    D implicit=E.leftCols(nx)-h*.5*rate.leftCols(nx);
    D explicit_step=E+(.5*h)*rate;
    explicit_step.rightCols(nu)*=2.;
    out.AB=implicit.partialPivLu().solve(explicit_step);
    // State costs are per metre, radian and second. Contact geometries remain
    // free to move in the actual simulation. No base servo is applied.
    const double sigma[6]={.027,.027,.02,.076,.076,.103};
    const double speed[6]={.27,.27,.25,.78,.78,1.};
    for(int j=0;j<NV;j++) {
        double x=j<6?sigma[j]:(j<21?.116:.127);
        double u=j<6?speed[j]:(j<21?1.88:2.45);
        L(j,j)+=std::pow(pos/x,2);
        L(j+NV,j+NV)+=std::pow(vel/u,2);
    }
    for(int j=0;j<nu;j++) L(nx+j,nx+j)+=1./std::pow(knob*lim[j],2);
    if(hit[0]!=0.) {
        J3 spot,W;
        mj_jacSite(m,d,spot.data(),W.data(),site);
        R3 n=Map<Mat3>(d->site_xmat+9*site).col(2);
        J3 normal=skew(n)*W;
        L.topLeftCorner(NV,NV).noalias()+=std::pow(racket/.009,2)*spot.transpose()*spot;
        L.topLeftCorner(NV,NV).noalias()+=std::pow(racket/.020,2)*normal.transpose()*normal;
        const V u=spot.transpose()*n;
        L.block(NV,NV,NV,NV).noalias()+=std::pow(racket/.48,2)*u*u.transpose();
    }
    out.penalty=L*(h/.01);
}

}  // namespace

extern "C" int g1_lqr(const mjModel* m,int n,int workers,int site,const double* motor,
        const double* times,const double* q,const double* v,const double* a,
        const double* f,const double* hits,const double* par,double* K) {
    std::vector<Dynamics> data(n);
    #pragma omp parallel num_threads(workers)
    {
        Data d(mj_makeData(m),mj_deleteData);
        #pragma omp for schedule(dynamic,12)
        for(int i=0;i<n;i++) {
            double h=i==n-1?times[n-1]-times[n-2]:times[i+1]-times[i];
            linearize(m,d.get(),q+NQ*i,v+NV*i,a+NV*i,f+NF*i,hits+8*i,h,site,motor,par,data[i]);
        }
    }
    constexpr int nx=2*NV,nu=29;
    D Vxx=data.back().penalty.topLeftCorner(nx,nx)*4.;
    for(int i=n-1;i>=0;i--) {
        const auto& d=data[i];
        D T=d.AB.transpose()*Vxx*d.AB+d.penalty;
        Eigen::LLT<D> usolve(T.bottomRightCorner(nu,nu));
        if(usolve.info()!=Eigen::Success) return i+1;
        auto gain=Map<Rows>(K+i*nx*nu,nu,nx);
        gain=usolve.solve(-T.bottomLeftCorner(nu,nx));
        Vxx=T.topLeftCorner(nx,nx);
        Vxx.noalias()+=T.topRightCorner(nx,nu)*gain;
        Vxx=(.5*(Vxx+Vxx.transpose())).eval();
    }
    return 0;
}

// Same camera measurement model as the inverse-dynamics initializer, now
// evaluated on each *motor rollout*. This kernel never accesses simulation
// state or sets an actuator. x is (batches, knots, NQ+NV), marks one window.
extern "C" int g1_projected_cost(const mjModel* m,int n,int batches,int threads,
    const double* x,const double* camera,const double* marks,double strength,
    double* score,double* H,double* grad,int relative) {
    if(n<=0 || batches<=0 || m->nq!=NQ || m->nv!=NV || strength<=0.) return 1;
    constexpr int NZD=2*NV+29;
    #pragma omp parallel num_threads(threads)
    {
        Data d(mj_makeData(m),mj_deleteData);
        double stats[COUNT];
        Residual r(H!=nullptr,stats);
        #pragma omp for schedule(static)
        for(int i=0;i<n*batches;i++) {
            r.n=0;
            stats[POSE]=0.;
            mju_copy(d->qpos,x+i*(NQ+NV),NQ);
            mj_kinematics(m,d.get());
            mj_comPos(m,d.get());
            project_pose(m,d.get(),r,camera,marks+(i%n)*36,strength,relative!=0);
            score[i]=stats[POSE];
            if(H && r.n>0) {
                auto a=r.jac.topLeftCorner(r.n,NV);
                Map<Rows> h(H+i*NZD*NZD,NZD,NZD);
                h.topLeftCorner(NV,NV).noalias()+=a.transpose()*a;
                Map<V>(grad+i*NZD,NV).noalias()+=a.transpose()*r.y.head(r.n);
            }
        }
    }
    return 0;
}
