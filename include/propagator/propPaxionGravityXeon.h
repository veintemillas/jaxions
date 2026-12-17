#ifndef _PROP_PAXION_GRAVITY_XEON_
#define _PROP_PAXION_GRAVITY_XEON_

#include <cmath>
#include <cstddef>

#include "enum-field.h"

/* External cosmological gravity for the WKB (paxion) field.  Phi is not
 * sourced by Upsilon: it obeys Phi''+4 H Phi'-(1/3) lap Phi=0, while the
 * Schrödinger field receives the exactly integrable local phase m_a R Phi. */
template<typename Float>
inline void rotatePaxionGravityXeonTyped(
	Float * __restrict__ re, Float * __restrict__ im,
	const Float * __restrict__ grav, const PropParms &ppar,
	const double dt, const size_t Vo, const size_t Vf)
{
	const Float coefficient = static_cast<Float>(-dt*ppar.massA*ppar.R);
	#pragma omp parallel for schedule(static)
	for (size_t idx=Vo; idx<Vf; ++idx)
	{
		const Float phase = coefficient*grav[idx];
		const Float sine = std::sin(phase);
		const Float cosine = std::cos(phase);
		const Float oldRe = re[idx];
		re[idx] = cosine*oldRe-sine*im[idx];
		im[idx] = sine*oldRe+cosine*im[idx];
	}
}

inline void rotatePaxionGravityXeon(
	void *re, void *im, const void *grav, const PropParms &ppar,
	const double dt, const size_t Vo, const size_t Vf,
	const FieldPrecision precision)
{
	if (precision == FIELD_DOUBLE)
		rotatePaxionGravityXeonTyped(
			static_cast<double *>(re), static_cast<double *>(im),
			static_cast<const double *>(grav), ppar, dt, Vo, Vf);
	else
		rotatePaxionGravityXeonTyped(
			static_cast<float *>(re), static_cast<float *>(im),
			static_cast<const float *>(grav), ppar, dt, Vo, Vf);
}

template<typename Float>
inline void updatePaxionGravityMomentumXeonTyped(
	const Float * __restrict__ grav, Float * __restrict__ gravP,
	const PropParms &ppar, const double dz, const double c,
	const size_t Vo, const size_t Vf)
{
	const size_t Lx = ppar.Lx;
	const size_t Sf = Lx*Lx;
	const Float dzc = static_cast<Float>(dz*c);
	const Float hubble = static_cast<Float>(ppar.Rp);
	#pragma omp parallel for schedule(static)
	for (size_t idx=Vo; idx<Vf; ++idx)
	{
		const size_t x = idx%Lx;
		const size_t y = (idx/Lx)%Lx;
		const Float center = grav[idx];
		Float lap = Float(0);
		for (size_t nv=1; nv<=ppar.Ng; ++nv)
		{
			const size_t px = x+nv >= Lx ? idx+nv-Lx : idx+nv;
			const size_t mx = x < nv ? idx+Lx-nv : idx-nv;
			const size_t py = y+nv >= Lx ? idx+nv*Lx-Sf : idx+nv*Lx;
			const size_t my = y < nv ? idx+Sf-nv*Lx : idx-nv*Lx;
			const size_t pz = idx+nv*Sf;
			const size_t mz = idx-nv*Sf;
			const Float coefficient = static_cast<Float>(ppar.PC[nv-1]*ppar.ood2a);
			lap += coefficient*(grav[px]+grav[mx]+grav[py]+grav[my]
			                         +grav[pz]+grav[mz]-Float(6)*center);
		}
		gravP[idx] += (-Float(4)*hubble*gravP[idx]+lap/Float(3))*dzc;
	}
}

inline void updatePaxionGravityMomentumXeon(
	const void *grav, void *gravP, const PropParms &ppar,
	const double dz, const double c, const size_t Vo, const size_t Vf,
	const FieldPrecision precision)
{
	if (precision == FIELD_DOUBLE)
		updatePaxionGravityMomentumXeonTyped(
			static_cast<const double *>(grav), static_cast<double *>(gravP),
			ppar, dz, c, Vo, Vf);
	else
		updatePaxionGravityMomentumXeonTyped(
			static_cast<const float *>(grav), static_cast<float *>(gravP),
			ppar, dz, c, Vo, Vf);
}

template<typename Float>
inline void updatePaxionGravityFieldXeonTyped(
	Float * __restrict__ grav, const Float * __restrict__ gravP,
	const Float step, const size_t Vo, const size_t Vf)
{
	#pragma omp parallel for schedule(static)
	for (size_t idx=Vo; idx<Vf; ++idx)
		grav[idx] += step*gravP[idx];
}

inline void updatePaxionGravityFieldXeon(
	void *grav, const void *gravP, const double dz, const double d,
	const size_t Vo, const size_t Vf, const FieldPrecision precision)
{
	if (precision == FIELD_DOUBLE)
		updatePaxionGravityFieldXeonTyped(
			static_cast<double *>(grav), static_cast<const double *>(gravP),
			static_cast<double>(dz*d), Vo, Vf);
	else
		updatePaxionGravityFieldXeonTyped(
			static_cast<float *>(grav), static_cast<const float *>(gravP),
			static_cast<float>(dz*d), Vo, Vf);
}

#endif
