#ifndef _PROP_THETA_GRAVITY_XEON_
#define _PROP_THETA_GRAVITY_XEON_

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "enum-field.h"

/*
 * CPU kernels for the coupled conformal axion and Newtonian potential.
 *
 * These deliberately live outside propThetaXeon.h: the ordinary theta
 * propagator neither knows about nor pays for the two gravity fields.  The
 * kick and drift are separate because Phi is stored in place.  All kick
 * regions must finish before the drift changes Phi, otherwise an MPI boundary
 * kick could mix old and new gravity values.
 */

template<typename Float, const bool wMod, const VqcdType VQcd>
inline void updateVThetaGravityXeonTyped(
	const Float * __restrict__ m, Float * __restrict__ v,
	const Float * __restrict__ grav, Float * __restrict__ gravP,
	const PropParms &ppar, const double dz, const double c,
	const size_t Vo, const size_t Vf)
{
	if (Vo >= Vf)
		return;

	const size_t NN = ppar.Ng;
	const size_t Lx = ppar.Lx;
	const size_t Sf = Lx*Lx;
	const size_t BO = NN*Sf;
	const Float R = static_cast<Float>(ppar.R);
	const Float invR = Float(1)/R;
	const Float zQ = static_cast<Float>(ppar.massA2*ppar.R*ppar.R*ppar.R);
	const Float Rpp = static_cast<Float>(ppar.Rpp);
	const Float hubble = static_cast<Float>(ppar.Rp);
	const Float xi = static_cast<Float>(ppar.n);
	const Float dzc = static_cast<Float>(dz*c);
	const Float period = Float(2)*static_cast<Float>(M_PI)*R;

	#pragma omp parallel for schedule(static)
	for (size_t idx = Vo; idx < Vf; ++idx)
	{
		const size_t x = idx % Lx;
		const size_t y = (idx/Lx) % Lx;
		const Float centerM = m[idx];
		const Float centerG = grav[idx];
		Float lapM = Float(0);
		Float lapG = Float(0);

		for (size_t nv = 1; nv <= NN; ++nv)
		{
			const size_t px = x+nv >= Lx ? idx+nv-Lx : idx+nv;
			const size_t mx = x < nv ? idx+Lx-nv : idx-nv;
			const size_t py = y+nv >= Lx ? idx+nv*Lx-Sf : idx+nv*Lx;
			const size_t my = y < nv ? idx+Sf-nv*Lx : idx-nv*Lx;
			const size_t pz = idx+nv*Sf;
			const size_t mz = idx-nv*Sf;
			const Float coefficient = static_cast<Float>(ppar.PC[nv-1]*ppar.ood2a);

			if (wMod)
			{
				lapM += coefficient*(
					std::remainder(m[px]-centerM, period)
				  + std::remainder(m[mx]-centerM, period)
				  + std::remainder(m[py]-centerM, period)
				  + std::remainder(m[my]-centerM, period)
				  + std::remainder(m[pz]-centerM, period)
				  + std::remainder(m[mz]-centerM, period));
			}
			else
			{
				lapM += coefficient*(m[px]+m[mx]+m[py]+m[my]+m[pz]+m[mz]
				                           - Float(6)*centerM);
			}
			lapG += coefficient*(grav[px]+grav[mx]+grav[py]+grav[my]
			                         + grav[pz]+grav[mz]-Float(6)*centerG);
		}

		const size_t vIdx = idx-BO;
		const Float phiP = gravP[idx];
		const Float temperature = hubble != Float(0)
			? -lapG/(Float(6)*hubble*hubble) + phiP/(Float(2)*hubble)
			  + centerG/Float(2)
			: centerG/Float(2);

		Float potential = Float(0);
		switch (VQcd & V_QCD)
		{
			case V_QCD0:
			case V_NONE:
				break;
			case V_QCDL:
				potential = zQ*centerM*invR;
				break;
			case V_QCDS:
				potential = zQ*std::sin(std::max(-Float(M_PI),
				                    std::min(Float(M_PI), centerM*invR)));
				break;
			default:
				potential = zQ*std::sin(centerM*invR);
				break;
		}

		const Float acceleration = (Float(1)-Float(4)*centerG)*lapM
			- Float(4)*phiP*(v[vIdx]-hubble*centerM)
			- potential*(Float(1)+xi*temperature-Float(2)*centerG)
			+ Rpp*centerM;
		v[vIdx] += acceleration*dzc;
		gravP[idx] += (-Float(4)*hubble*phiP + lapG/Float(3))*dzc;
	}
}

template<const bool wMod, const VqcdType VQcd>
inline void updateVThetaGravityXeon(
	const void * __restrict__ m, void * __restrict__ v,
	const void * __restrict__ grav, void * __restrict__ gravP,
	const PropParms &ppar, const double dz, const double c,
	const size_t Vo, const size_t Vf, const FieldPrecision precision)
{
	if (precision == FIELD_DOUBLE)
		updateVThetaGravityXeonTyped<double,wMod,VQcd>(
			static_cast<const double *>(m), static_cast<double *>(v),
			static_cast<const double *>(grav), static_cast<double *>(gravP),
			ppar, dz, c, Vo, Vf);
	else
		updateVThetaGravityXeonTyped<float,wMod,VQcd>(
			static_cast<const float *>(m), static_cast<float *>(v),
			static_cast<const float *>(grav), static_cast<float *>(gravP),
			ppar, dz, c, Vo, Vf);
}

/* Angular gravity kick for q=Theta-shift*pi and v=Theta'.  The Hubble and
 * metric friction is centered across the kick, which solves
 * v+ - v- = h[-Gamma(v+ + v-)/2 + force] algebraically. */
template<typename Float, const bool wMod, const VqcdType VQcd>
inline void updateVThetaAngularGravityXeonTyped(
	const Float * __restrict__ m, Float * __restrict__ v,
	const Float * __restrict__ grav, Float * __restrict__ gravP,
	const PropParms &ppar, const double dz, const double c,
	const size_t Vo, const size_t Vf, const int thetaShift)
{
	if (Vo >= Vf) return;
	const size_t NN = ppar.Ng, Lx = ppar.Lx, Sf = Lx*Lx, BO = NN*Sf;
	const Float massR2 = static_cast<Float>(ppar.massA2*ppar.R*ppar.R);
	const Float hubble = static_cast<Float>(ppar.Rp);
	const Float xi = static_cast<Float>(ppar.n);
	const Float h = static_cast<Float>(dz*c);
	const Float period = Float(2)*static_cast<Float>(M_PI);
	const Float potentialSign = (std::abs(thetaShift)%2) ? Float(-1) : Float(1);

	#pragma omp parallel for schedule(static)
	for (size_t idx=Vo; idx<Vf; ++idx)
	{
		const size_t x=idx%Lx, y=(idx/Lx)%Lx;
		const Float q=m[idx], phi=grav[idx], phiP=gravP[idx];
		Float lapQ=0, lapG=0;
		for (size_t nv=1; nv<=NN; ++nv)
		{
			const size_t px=x+nv>=Lx?idx+nv-Lx:idx+nv;
			const size_t mx=x<nv?idx+Lx-nv:idx-nv;
			const size_t py=y+nv>=Lx?idx+nv*Lx-Sf:idx+nv*Lx;
			const size_t my=y<nv?idx+Sf-nv*Lx:idx-nv*Lx;
			const size_t pz=idx+nv*Sf, mz=idx-nv*Sf;
			const Float a=static_cast<Float>(ppar.PC[nv-1]*ppar.ood2a);
			if (wMod)
				lapQ += a*(std::remainder(m[px]-q,period)+std::remainder(m[mx]-q,period)
				          +std::remainder(m[py]-q,period)+std::remainder(m[my]-q,period)
				          +std::remainder(m[pz]-q,period)+std::remainder(m[mz]-q,period));
			else
				lapQ += a*(m[px]+m[mx]+m[py]+m[my]+m[pz]+m[mz]-Float(6)*q);
			lapG += a*(grav[px]+grav[mx]+grav[py]+grav[my]+grav[pz]+grav[mz]-Float(6)*phi);
		}
		const Float temperature = hubble != Float(0)
			? -lapG/(Float(6)*hubble*hubble)+phiP/(Float(2)*hubble)+phi/Float(2)
			: phi/Float(2);
		Float potential=0;
		switch (VQcd & V_QCD)
		{
			case V_QCD0: case V_NONE: break;
			case V_QCDL: potential=massR2*(q+static_cast<Float>(thetaShift)*Float(M_PI)); break;
			case V_QCDS:
			default: potential=massR2*potentialSign*std::sin(q); break;
		}
		const Float force=(Float(1)-Float(4)*phi)*lapQ
			-potential*(Float(1)+xi*temperature-Float(2)*phi);
		const Float gamma=Float(2)*hubble+Float(4)*phiP;
		const size_t vi=idx-BO;
		v[vi]=(v[vi]*(Float(1)-Float(.5)*h*gamma)+h*force)
		      /(Float(1)+Float(.5)*h*gamma);
		gravP[idx] += (-Float(4)*hubble*phiP+lapG/Float(3))*h;
	}
}

template<const bool wMod, const VqcdType VQcd>
inline void updateVThetaAngularGravityXeon(
	const void *m, void *v, const void *grav, void *gravP,
	const PropParms &ppar, const double dz, const double c,
	const size_t Vo, const size_t Vf, const FieldPrecision precision,
	const int thetaShift)
{
	if (precision == FIELD_DOUBLE)
		updateVThetaAngularGravityXeonTyped<double,wMod,VQcd>(
			static_cast<const double*>(m),static_cast<double*>(v),
			static_cast<const double*>(grav),static_cast<double*>(gravP),
			ppar,dz,c,Vo,Vf,thetaShift);
	else
		updateVThetaAngularGravityXeonTyped<float,wMod,VQcd>(
			static_cast<const float*>(m),static_cast<float*>(v),
			static_cast<const float*>(grav),static_cast<float*>(gravP),
			ppar,dz,c,Vo,Vf,thetaShift);
}

template<typename Float, const bool wMod>
inline void updateMThetaGravityXeonTyped(
	const Float * __restrict__ m, const Float * __restrict__ v,
	Float * __restrict__ mOut, Float * __restrict__ grav,
	const Float * __restrict__ gravP, const size_t BO,
	const size_t Vo, const size_t Vf, const Float dzd, const Float R)
{
	const Float period = Float(2)*static_cast<Float>(M_PI)*R;
	#pragma omp parallel for schedule(static)
	for (size_t idx = Vo; idx < Vf; ++idx)
	{
		Float nextM = m[idx] + v[idx-BO]*dzd;
		if (wMod)
			nextM = std::remainder(nextM, period);
		mOut[idx] = nextM;
		grav[idx] += gravP[idx]*dzd;
	}
}

template<const bool wMod>
inline void updateMThetaGravityXeon(
	const void * __restrict__ m, const void * __restrict__ v,
	void * __restrict__ mOut, void * __restrict__ grav,
	const void * __restrict__ gravP, const PropParms &ppar,
	const double dz, const double d, const size_t Vo, const size_t Vf,
	const FieldPrecision precision)
{
	const size_t BO = ppar.Ng*ppar.Lx*ppar.Lx;
	if (precision == FIELD_DOUBLE)
		updateMThetaGravityXeonTyped<double,wMod>(
			static_cast<const double *>(m), static_cast<const double *>(v),
			static_cast<double *>(mOut), static_cast<double *>(grav),
			static_cast<const double *>(gravP), BO, Vo, Vf,
			static_cast<double>(dz*d), static_cast<double>(ppar.R));
	else
		updateMThetaGravityXeonTyped<float,wMod>(
			static_cast<const float *>(m), static_cast<const float *>(v),
			static_cast<float *>(mOut), static_cast<float *>(grav),
			static_cast<const float *>(gravP), BO, Vo, Vf,
			static_cast<float>(dz*d), static_cast<float>(ppar.R));
}

template<const bool wMod>
inline void updateMThetaAngularGravityXeon(
	const void *m, const void *v, void *mOut, void *grav, const void *gravP,
	const PropParms &ppar, const double dz, const double d,
	const size_t Vo, const size_t Vf, const FieldPrecision precision)
{
	const size_t BO=ppar.Ng*ppar.Lx*ppar.Lx;
	if (precision == FIELD_DOUBLE)
		updateMThetaGravityXeonTyped<double,wMod>(static_cast<const double*>(m),
			static_cast<const double*>(v),static_cast<double*>(mOut),static_cast<double*>(grav),
			static_cast<const double*>(gravP),BO,Vo,Vf,dz*d,1.0);
	else
		updateMThetaGravityXeonTyped<float,wMod>(static_cast<const float*>(m),
			static_cast<const float*>(v),static_cast<float*>(mOut),static_cast<float*>(grav),
			static_cast<const float*>(gravP),BO,Vo,Vf,static_cast<float>(dz*d),1.0f);
}

#endif
