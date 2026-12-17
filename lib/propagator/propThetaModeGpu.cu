#include <cmath>
#include <cstdio>

#include <cuda_runtime.h>

#include "cudaErrors.h"
#include "propagator/propThetaModeGpu.h"

namespace
{
__device__ __forceinline__ double phiTransfer(const double x)
{
	if (fabs(x) < 1.e-3)
	{
		const double x2 = x*x;
		return 1.0-x2/10.0+x2*x2/280.0-x2*x2*x2/15120.0;
	}
	return 3.0*(sin(x)-x*cos(x))/(x*x*x);
}

__device__ __forceinline__ double phiPrimeTransfer(const double x)
{
	if (fabs(x) < 1.e-3)
	{
		const double x2 = x*x;
		return -x/5.0+x*x2/70.0-x*x2*x2/2520.0;
	}
	const double x2 = x*x;
	return 3.0*((x2-3.0)*sin(x)+3.0*x*cos(x))/(x2*x2);
}

__device__ __forceinline__ double acceleration(
	const double psi, const double k, const double k2, const double phi0,
	const double theta0, const double thetaPrimeR, const double R,
	const double Rpp, const double mass2, const double eta,
	const double beta, const bool sourceEnabled)
{
	const double massCos = mass2*R*R*cos(theta0);
	double source = 0.0;
	if (sourceEnabled)
	{
		constexpr double inverseSqrtThree =
			0.57735026918962576450914878050195746;
		const double soundK = k*inverseSqrtThree;
		const double x = soundK*eta;
		const double phi = phi0*phiTransfer(x);
		const double phiPrime = phi0*soundK*phiPrimeTransfer(x);
		const double keta = k*eta;
		const double deltaRadiation = (2.0/3.0)*keta*keta*phi
		                            +2.0*eta*phiPrime+2.0*phi;
		source = -4.0*phiPrime*thetaPrimeR
		       +mass2*R*R*R*sin(theta0)
		        *(2.0*phi+0.25*beta*deltaRadiation);
	}
	return (Rpp-massCos-k2)*psi+source;
}

__global__ void thetaModeKernel(
	const double *psi, double *psiPrime, double *psiNext,
	const double *phi0, const double *k, const double *k2,
	const size_t numberModes, const bool epsilonMode,
	const double epsilonTheta0, const double epsilonThetaPrimeR,
	const double R, const double Rp, const double Rpp,
	const double mass2, const double eta, const double beta,
	const double kick, const double drift, const bool sourceEnabled)
{
	/* Mode zero supplies the homogeneous background.  Keeping it untouched
	 * here prevents a race while the other blocks read that background. */
	const size_t mode = 1+threadIdx.x+size_t(blockIdx.x)*blockDim.x;
	if (mode >= numberModes)
		return;
	const double theta0 = epsilonMode ? epsilonTheta0 : psi[0]/R;
	const double thetaPrimeR = epsilonMode ? epsilonThetaPrimeR
	                                      : psiPrime[0]-psi[0]*Rp;
	const double velocity = psiPrime[mode]+kick*acceleration(
		psi[mode], k[mode], k2[mode], phi0[mode], theta0,
		thetaPrimeR, R, Rpp, mass2, eta, beta, sourceEnabled);
	psiPrime[mode] = velocity;
	psiNext[mode] = psi[mode]+drift*velocity;
}

__global__ void thetaBackgroundKernel(
	const double *psi, double *psiPrime, double *psiNext,
	const double R, const double Rpp, const double mass2,
	const double kick, const double drift)
{
	const double theta0 = psi[0]/R;
	/* Mode zero is the nonlinear homogeneous background, not the k=0
	 * member of the linear perturbation equation.  For Psi=R*Theta,
	 *
	 *   Psi'' = (R''/R) Psi - m_a^2 R^3 sin(Theta).
	 *
	 * In particular, replacing sin(Theta) by Theta*cos(Theta) near the
	 * hilltop changes the force sign and can reverse the velocity as soon as
	 * the epsilon representation is handed to Psi. */
	const double acceleration0 = Rpp*psi[0]
	                           -mass2*R*R*R*sin(theta0);
	const double velocity = psiPrime[0]+kick*acceleration0;
	psiPrime[0] = velocity;
	psiNext[0] = psi[0]+drift*velocity;
}

__global__ void setBackgroundKernel(double *psi, double *psiPrime,
	                                 const double value,
	                                 const double derivative)
{
	psi[0] = value;
	psiPrime[0] = derivative;
}
}

void propagateThetaModesGpu(Scalar *field, void *psi_, void *psiNext_,
	                         const PropParms ppar,
	                         const double dt,
	                         const double kickCoefficient,
	                         const double driftCoefficient)
{
	const double *psi = static_cast<const double *>(psi_);
	double *psiNext = static_cast<double *>(psiNext_);
	const bool epsilonMode = field->EpsilonZeroMode();
	const double R = ppar.R;
	const double epsilonTheta0 = epsilonMode
		? std::acos(-1.0)-*field->epsilonV() : 0.0;
	const double epsilonThetaPrimeR = epsilonMode
		? -R*(*field->epsilonPV()) : 0.0;
	const double kick = dt*kickCoefficient;
	const double drift = dt*driftCoefficient;
	constexpr unsigned threads = 256;
	const size_t count = field->NModes() > 0 ? field->NModes()-1 : 0;
	if (count > 0)
	{
		const unsigned blocks = unsigned((count+threads-1)/threads);
		thetaModeKernel<<<blocks,threads>>>(
			psi,
			static_cast<double *>(field->v_aGpu()),
			psiNext,
			static_cast<const double *>(field->g_aGpu()),
			static_cast<const double *>(field->k_Gpu()),
			static_cast<const double *>(field->k2_Gpu()), field->NModes(),
			epsilonMode,epsilonTheta0,epsilonThetaPrimeR,R,ppar.Rp,ppar.Rpp,
			ppar.massA2,ppar.ct,ppar.n,
			kick,drift,!ppar.rhsoff);
	}

	if (!epsilonMode && field->NModes() > 0)
	{
		thetaBackgroundKernel<<<1,1>>>(
			psi,
			static_cast<double *>(field->v_aGpu()),
			psiNext,R,ppar.Rpp,ppar.massA2,kick,drift);
	}
	else if (epsilonMode)
	{
		const double denominator = 1.0+ppar.Rp*kick;
		const double acceleration0 = ppar.massA2*R*R
		                           *std::sin(*field->epsilonV());
		const double velocity =
			((1.0-ppar.Rp*kick)*(*field->epsilonPV())
			 +kick*acceleration0)/denominator;
		*field->epsilonPV() = velocity;
		*field->epsilonV() += drift*velocity;
	}
	/* Check launch configuration without synchronizing every RKN stage.  The
	 * ordered default stream and the measurement downloads provide the needed
	 * synchronization points. */
	checkCudaErrors(cudaPeekAtLastError());
}

void setThetaModeBackgroundGpu(void *psi, void *psiPrime,
	                           const double value,
	                           const double derivative)
{
	setBackgroundKernel<<<1,1>>>(static_cast<double *>(psi),
		static_cast<double *>(psiPrime),value,derivative);
	checkCudaErrors(cudaPeekAtLastError());
}
