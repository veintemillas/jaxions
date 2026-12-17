#include <cmath>
#include <complex>

#include "gen/kmfunctions.h"
#include "propagator/propPaxionMode.h"
#include "utils/logger.h"

namespace
{
using Complex = std::complex<double>;

struct SelfCoefficients
{
	double g = 0.0;
	double A = 0.0;
	double bMagnitude = 0.0;
};

SelfCoefficients selfCoefficients(const double number, const double mass,
                                 const double R)
{
	SelfCoefficients result;
	const double omega = mass*R;
	if (!(omega > 0.0) || !(number > 0.0))
		return result;
	const double x2 = number/(2.0*mass*R*R*R);
	const double x = std::sqrt(x2);
	double h, xhp;
	if (x < 1.e-4)
	{
		const double x4 = x2*x2;
		h = -0.5*x2+x4/12.0;
		xhp = -x2+x4/3.0;
	}
	else
	{
		const double j1 = ::j1(2.0*x);
		h = j1/x-1.0;
		xhp = 2.0*(x*::j0(2.0*x)-j1)/x;
	}
	result.g = 0.5*omega*h;
	result.A = result.g+0.25*omega*xhp;
	result.bMagnitude = 0.25*omega*xhp;
	return result;
}

Complex phiSource(Scalar *field, const size_t mode, const double eta,
                  const double omega, const double beta,
                  const Complex homogeneous)
{
	if (mode == 0 || field->BckGnd()->ICData().lme_no_rhs
	              || field->BckGnd()->ICData().paxion_no_rhs)
		return Complex(0.0,0.0);
	const double k = static_cast<const double *>(field->k_Cpu())[mode];
	const double phi0 = static_cast<const double *>(field->g_aCpu())[mode];
	const double x = k*eta/KM::sqrtThree;
	const double phi = phi0*KM::phi(x);
	const double phiPrime = phi0*(k/KM::sqrtThree)*KM::phiPrime(x);
	const double keta = k*eta;
	const double deltaRadiation = (2.0/3.0)*keta*keta*phi
	                            +2.0*eta*phiPrime+2.0*phi;
	return omega*(phi+beta*deltaRadiation/8.0)*homogeneous;
}
}

void thetaModesToPaxion(Scalar *field)
{
	if (field == nullptr || field->NModes() == 0)
		return;
	double *re = static_cast<double *>(field->m_aCpu());
	double *im = static_cast<double *>(field->v_aCpu());
	double *workspace = static_cast<double *>(field->m2_aCpu());
	const double eta = *field->zV();
	const double R = *field->RV();
	const double mass = field->AxionMass();
	const double omega = mass*R;
	if (!(omega > 0.0))
	{
		LogError("[paxion modes] Cannot convert at zero conformal mass");
		return;
	}
	const double zeta = field->BckGnd()->DlogMARDlogct(eta)/(2.0*eta*omega);
	const double root = std::sqrt(omega/2.0);

	/* The zero mode may still be represented by epsilon rather than Psi. */
	if (field->EpsilonZeroMode())
	{
		const double pi = std::acos(-1.0);
		const double theta = pi-*field->epsilonV();
		const double thetaPrime = -*field->epsilonPV();
		const long long vacuum = std::llround(theta/(2.0*pi));
		const double q = theta-2.0*pi*double(vacuum);
		const double H = field->BckGnd()->Rp(eta);
		re[0] = R*q;
		im[0] = R*(thetaPrime+H*q);
		field->setThetaShift(int(2*vacuum));
	}

	#pragma omp parallel for schedule(static)
	for (size_t mode=0; mode<field->NModes(); ++mode)
	{
		const double psi = re[mode];
		const double psiPrime = im[mode];
		const double realPart = root*psi;
		re[mode] = realPart;
		im[mode] = psiPrime/(2.0*root)+zeta*realPart;
		workspace[mode] = re[mode];
	}
	field->setEpsilonZeroMode(false);
	field->setPaxionMode(true);
	field->transferModesDev();
	LogMsg(VERB_NORMAL,
	       "[paxion modes] Converted %zu radial modes at tau %.9e; zeta %.6e",
	       field->NModes(), eta, zeta);
}

void propagatePaxionModesCpu(Scalar *field, const double dt)
{
	double *re = static_cast<double *>(field->m_aCpu());
	double *im = static_cast<double *>(field->v_aCpu());
	const double etaMid = *field->zV()+0.5*dt;
	const double R = field->BckGnd()->R(etaMid);
	const double mass = std::sqrt(field->BckGnd()->AxionMass2(etaMid));
	const double omega = mass*R;
	const double beta = field->BckGnd()->DlogCHIlogT(etaMid);
	const Complex u0(re[0],im[0]);
	const double number = std::norm(u0);
	const SelfCoefficients self = selfCoefficients(number,mass,R);
	const Complex u0Mid = u0*std::exp(Complex(0.0,-0.5*dt*self.g));
	const Complex u0End = u0*std::exp(Complex(0.0,-dt*self.g));
	const Complex backgroundPhase = number > 0.0
		? u0Mid*u0Mid/number : Complex(1.0,0.0);
	const Complex B = self.bMagnitude*backgroundPhase;

	#pragma omp parallel for schedule(static)
	for (size_t mode=1; mode<field->NModes(); ++mode)
	{
		const double k2 = static_cast<const double *>(field->k2_Cpu())[mode];
		const double diagonal = k2/(2.0*omega)+self.A;
		const Complex source = phiSource(field,mode,etaMid,omega,beta,u0Mid);
		auto rhs = [=](const Complex value) {
			return Complex(0.0,-1.0)
			     *(diagonal*value+B*std::conj(value)+source);
		};
		const Complex value(re[mode],im[mode]);
		const Complex k1 = rhs(value);
		const Complex k2s = rhs(value+0.5*dt*k1);
		const Complex k3 = rhs(value+0.5*dt*k2s);
		const Complex k4 = rhs(value+dt*k3);
		const Complex updated = value+(dt/6.0)*(k1+2.0*k2s+2.0*k3+k4);
		re[mode] = updated.real();
		im[mode] = updated.imag();
	}
	re[0] = u0End.real();
	im[0] = u0End.imag();
}
