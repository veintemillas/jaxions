#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include <fftw3.h>

#include "gen/kmfunctions.h"

namespace
{
constexpr double tolerance = 2.0e-12;

double relativeError(const double value, const double reference)
{
	return std::abs(value - reference)/std::max(std::abs(reference), 1.0e-300);
}

bool checkClose(const char *name, const double value, const double reference,
                const double allowed = tolerance)
{
	const double error = relativeError(value, reference);
	std::printf("%-38s value=% .16e reference=% .16e rel.err=% .3e\n",
	            name, value, reference, error);
	if (!std::isfinite(value) || error > allowed)
	{
		std::fprintf(stderr, "FAILED: %s\n", name);
		return false;
	}
	return true;
}

int signedMode(const int index, const int length)
{
	return index <= length/2 ? index : index - length;
}

size_t index3(const int x, const int y, const int z, const int length)
{
	return static_cast<size_t>((x*length + y)*length + z);
}
}

int main()
{
	/* Odd N avoids self-conjugate Nyquist planes, making the Hermitian test
	 * field and its mode counting completely transparent. */
	constexpr int length = 7;
	constexpr double boxLength = 6.0;
	constexpr double velocityScale = 3.25;
	const double pi = std::acos(-1.0);
	const double volume = boxLength*boxLength*boxLength;
	const double fundamental = 2.0*pi/boxLength;
	const double k1Mpc = KM::amnesiaK1Mpc;
	bool passed = true;

	std::printf("KM continuum/box/FFT normalization diagnostic\n");
	std::printf("A_s=%.8g  n_s=%.8g  k1=%.8g Mpc^-1  L=%.8g\n",
	            KM::primordialScalarAmplitude, KM::primordialScalarIndex,
	            k1Mpc, boxLength);
	const double pivotTilt = std::pow(
		k1Mpc/KM::primordialPivotMpc, KM::primordialScalarIndex - 1.0);
	std::printf("Power tilt at k_code=1: (k1/k_pivot)^(n_s-1) = %.12g\n\n",
	            pivotTilt);

	/* Recover the input continuum dimensionless spectrum from individual
	 * intensive finite-box coefficients:
	 *
	 *   Delta_Phi^2 = V k^3 |Phi_n|^2/(2 pi^2).
	 */
	for (const double k : {fundamental, 2.0*fundamental, 3.0*fundamental})
	{
		const double phi = KM::primordialPhiBoxAmplitude(k, boxLength, k1Mpc);
		const double recovered = volume*k*k*k*phi*phi/(2.0*pi*pi);
		const double expected = KM::primordialPhiDimensionlessPower(k, k1Mpc);
		char label[96];
		std::snprintf(label, sizeof(label), "Delta_Phi^2 recovered at k=%.6g", k);
		passed &= checkClose(label, recovered, expected);
	}

	/* The superhorizon KM transfer is Psi_k = velocityScale*Phi_k*u(x),
	 * with u(0)=-1/2.  Check both the transfer ratio and the corresponding
	 * dimensionless Psi power. */
	const double earlyX = 1.0e-5;
	const KM::Transfer early = KM::smallXTransfer(earlyX);
	const double earlyK = 2.0*fundamental;
	const double earlyPhi = KM::primordialPhiBoxAmplitude(
		earlyK, boxLength, k1Mpc);
	const double earlyPsi = velocityScale*earlyPhi*early.value;
	passed &= checkClose("Psi/(velocityScale Phi)",
	                     earlyPsi/(velocityScale*earlyPhi), early.value);
	passed &= checkClose("superhorizon transfer u(x)", early.value, -0.5,
	                     3.0e-10);
	const double recoveredPsiPower =
		volume*earlyK*earlyK*earlyK*earlyPsi*earlyPsi/(2.0*pi*pi);
	const double expectedPsiPower = velocityScale*velocityScale
	                              *early.value*early.value
	                              *KM::primordialPhiDimensionlessPower(
		                                  earlyK, k1Mpc);
	passed &= checkClose("Delta_Psi^2 from early transfer",
	                     recoveredPsiPower, expectedPsiPower);

	/* Fill a complete Hermitian Fourier cube with the same intensive box
	 * coefficients used by confKM.  FFTW_BACKWARD is unnormalised:
	 *
	 *   field_j = sum_n mode_n exp(+2 pi i n.j/N).
	 *
	 * Consequently Parseval requires mean_j |field_j|^2 = sum_n |mode_n|^2.
	 */
	const size_t sites = static_cast<size_t>(length)*length*length;
	auto *modes = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex)*sites));
	if (modes == nullptr)
	{
		std::fprintf(stderr, "FAILED: FFTW allocation\n");
		return 1;
	}
	for (int ix = 0; ix < length; ++ix)
		for (int iy = 0; iy < length; ++iy)
			for (int iz = 0; iz < length; ++iz)
			{
				const int nx = signedMode(ix, length);
				const int ny = signedMode(iy, length);
				const int nz = signedMode(iz, length);
				const double shell = std::sqrt(double(nx*nx + ny*ny + nz*nz));
				const double k = fundamental*shell;
				const double amplitude = KM::primordialPhiBoxAmplitude(
					k, boxLength, k1Mpc);
				/* This odd function of n guarantees mode(-n)=mode(n)^*. */
				const double phase = 0.173*nx + 0.287*ny + 0.419*nz;
				const size_t index = index3(ix, iy, iz, length);
				modes[index][0] = amplitude*std::cos(phase);
				modes[index][1] = amplitude*std::sin(phase);
			}

	double modeNorm = 0.0;
	for (size_t index = 0; index < sites; ++index)
		modeNorm += modes[index][0]*modes[index][0]
		          + modes[index][1]*modes[index][1];

	fftw_plan inverse = fftw_plan_dft_3d(
		length, length, length, modes, modes, FFTW_BACKWARD, FFTW_ESTIMATE);
	if (inverse == nullptr)
	{
		std::fprintf(stderr, "FAILED: FFTW plan creation\n");
		fftw_free(modes);
		return 1;
	}
	fftw_execute(inverse);

	double positionNorm = 0.0;
	double maximumImaginary = 0.0;
	double maximumReal = 0.0;
	for (size_t index = 0; index < sites; ++index)
	{
		positionNorm += modes[index][0]*modes[index][0]
		              + modes[index][1]*modes[index][1];
		maximumReal = std::max(maximumReal, std::abs(modes[index][0]));
		maximumImaginary = std::max(maximumImaginary, std::abs(modes[index][1]));
	}
	positionNorm /= double(sites);
	passed &= checkClose("FFTW Parseval: <|Phi(x)|^2>",
	                     positionNorm, modeNorm);
	passed &= checkClose("Hermitian inverse imaginary fraction",
	                     maximumImaginary/std::max(maximumReal, 1.0e-300), 0.0,
	                     2.0e-12);

	fftw_destroy_plan(inverse);
	fftw_free(modes);

	std::printf("\n%s\n", passed ? "PASS" : "FAIL");
	return passed ? 0 : 1;
}
