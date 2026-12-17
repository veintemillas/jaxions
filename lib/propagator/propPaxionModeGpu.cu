#include <cmath>
#include <cstdio>

#include <cuda_runtime.h>

#include "cudaErrors.h"
#include "propagator/propPaxionMode.h"

namespace
{
struct Pair { double re, im; };

__device__ __forceinline__ Pair add(Pair a, Pair b)
{
	return {a.re+b.re,a.im+b.im};
}

__device__ __forceinline__ Pair scale(Pair a, double s)
{
	return {s*a.re,s*a.im};
}

__device__ __forceinline__ void selfCoefficients(double number, double mass,
                                                  double R, double &g,
                                                  double &A, double &bmag)
{
	g=A=bmag=0.0;
	const double omega=mass*R;
	if (!(omega>0.0) || !(number>0.0)) return;
	const double x2=number/(2.0*mass*R*R*R);
	const double x=sqrt(x2);
	double h,xhp;
	if (x<1.e-4) {
		const double x4=x2*x2;
		h=-0.5*x2+x4/12.0;
		xhp=-x2+x4/3.0;
	} else {
		const double j1v=j1(2.0*x);
		h=j1v/x-1.0;
		xhp=2.0*(x*j0(2.0*x)-j1v)/x;
	}
	g=0.5*omega*h;
	A=g+0.25*omega*xhp;
	bmag=0.25*omega*xhp;
}

__device__ __forceinline__ double phiTransfer(double x)
{
	if (fabs(x)<1.e-3) {
		const double x2=x*x;
		return 1.0-x2/10.0+x2*x2/280.0-x2*x2*x2/15120.0;
	}
	return 3.0*(sin(x)-x*cos(x))/(x*x*x);
}

__device__ __forceinline__ double phiPrimeTransfer(double x)
{
	if (fabs(x)<1.e-3) {
		const double x2=x*x;
		return -x/5.0+x*x2/70.0-x*x2*x2/2520.0;
	}
	const double x2=x*x;
	return 3.0*((x2-3.0)*sin(x)+3.0*x*cos(x))/(x2*x2);
}

__device__ __forceinline__ Pair rhs(Pair value, double diagonal, Pair B,
                                     Pair source)
{
	/* diagonal*z+B*conj(z)+source, followed by multiplication by -i. */
	const Pair term = {
		diagonal*value.re+B.re*value.re+B.im*value.im+source.re,
		diagonal*value.im+B.im*value.re-B.re*value.im+source.im
	};
	return {term.im,-term.re};
}

__global__ void paxionModeKernel(double *re, double *im, const double *k,
                                 const double *k2, const double *phi0,
                                 size_t nmodes, double eta, double R,
                                 double mass, double beta, double dt,
                                 bool sourceEnabled)
{
	const size_t mode=1+threadIdx.x+size_t(blockIdx.x)*blockDim.x;
	if (mode>=nmodes) return;
	const double omega=mass*R;
	const Pair u0={re[0],im[0]};
	const double number=u0.re*u0.re+u0.im*u0.im;
	double g,A,bmag;
	selfCoefficients(number,mass,R,g,A,bmag);
	const double c=cos(0.5*dt*g), s=sin(0.5*dt*g);
	const Pair u0mid={u0.re*c+u0.im*s,u0.im*c-u0.re*s};
	Pair B={bmag,0.0};
	if (number>0.0) {
		B.re=bmag*(u0mid.re*u0mid.re-u0mid.im*u0mid.im)/number;
		B.im=bmag*(2.0*u0mid.re*u0mid.im)/number;
	}
	const double sqrtThree=1.73205080756887729353;
	const double x=k[mode]*eta/sqrtThree;
	const double phi=phi0[mode]*phiTransfer(x);
	const double phiPrime=phi0[mode]*(k[mode]/sqrtThree)*phiPrimeTransfer(x);
	const double keta=k[mode]*eta;
	const double deltaR=(2.0/3.0)*keta*keta*phi+2.0*eta*phiPrime+2.0*phi;
	const double forcing=sourceEnabled
		? omega*(phi+beta*deltaR/8.0) : 0.0;
	const Pair source=scale(u0mid,forcing);
	const double diagonal=k2[mode]/(2.0*omega)+A;
	const Pair value={re[mode],im[mode]};
	const Pair r1=rhs(value,diagonal,B,source);
	const Pair r2=rhs(add(value,scale(r1,0.5*dt)),diagonal,B,source);
	const Pair r3=rhs(add(value,scale(r2,0.5*dt)),diagonal,B,source);
	const Pair r4=rhs(add(value,scale(r3,dt)),diagonal,B,source);
	const Pair result=add(value,scale(add(add(r1,scale(r2,2.0)),
	                                      add(scale(r3,2.0),r4)),dt/6.0));
	re[mode]=result.re;
	im[mode]=result.im;
}

__global__ void paxionBackgroundKernel(double *re, double *im, double R,
                                       double mass, double dt)
{
	const Pair u0={re[0],im[0]};
	const double number=u0.re*u0.re+u0.im*u0.im;
	double g,A,bmag;
	selfCoefficients(number,mass,R,g,A,bmag);
	const double c=cos(dt*g),s=sin(dt*g);
	re[0]=u0.re*c+u0.im*s;
	im[0]=u0.im*c-u0.re*s;
}
}

void propagatePaxionModesGpu(Scalar *field, const double dt)
{
	const double etaMid=*field->zV()+0.5*dt;
	const double R=field->BckGnd()->R(etaMid);
	const double mass=sqrt(field->BckGnd()->AxionMass2(etaMid));
	const double beta=field->BckGnd()->DlogCHIlogT(etaMid);
	constexpr unsigned threads=256;
	const size_t count=field->NModes()>0 ? field->NModes()-1 : 0;
	if (count>0) {
		const unsigned blocks=unsigned((count+threads-1)/threads);
		paxionModeKernel<<<blocks,threads>>>(
			static_cast<double *>(field->m_aGpu()),
			static_cast<double *>(field->v_aGpu()),
			static_cast<const double *>(field->k_Gpu()),
			static_cast<const double *>(field->k2_Gpu()),
			static_cast<const double *>(field->g_aGpu()),field->NModes(),
			etaMid,R,mass,beta,dt,
			!(field->BckGnd()->ICData().lme_no_rhs
			  || field->BckGnd()->ICData().paxion_no_rhs));
	}
	paxionBackgroundKernel<<<1,1>>>(
		static_cast<double *>(field->m_aGpu()),
		static_cast<double *>(field->v_aGpu()),R,mass,dt);
	CudaCheckError();
}
