#ifndef JAXIONS_GEN_KMFUNCTIONS_H
#define JAXIONS_GEN_KMFUNCTIONS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace KM
{
	constexpr double tableMinimum = 0.1;
	constexpr double tableMaximum = 10.0;
	constexpr double tableStep = 0.01;
	constexpr size_t tableSize = 991;
	constexpr double integrationStep = 0.001;
	constexpr double sqrtThree = 1.73205080756887729353;
	constexpr const char *tableFile = "out/thetaktable.dat";
	constexpr double amnesiaK1Mpc = 4.14e7;
	constexpr double primordialScalarAmplitude = 2.1e-9;
	constexpr double primordialScalarIndex = 0.9649;
	constexpr double primordialPivotMpc = 0.05;
	constexpr double phiFromCurvatureSquared = 4.0/9.0;
	constexpr double primordialHalfTilt = 0.5*(primordialScalarIndex - 1.0);
	constexpr double primordialKExponent = primordialHalfTilt - 1.5;

	/* Primordial normalization conventions
	 * ------------------------------------
	 * The continuum spectrum is
	 *
	 *   Delta_Phi^2(k_phys) = (4/9) A_s (k_phys/k_pivot)^(n_s-1),
	 *   P_Phi(k)            = 2 pi^2 Delta_Phi^2(k)/k^3.
	 *
	 * In a periodic box of code volume L^3, the intensive Fourier-series
	 * coefficient used by the unnormalised FFTW backward transform obeys
	 *
	 *   <|Phi_n|^2> = P_Phi(k_n)/L_phys^3
	 *               = 2 pi^2 Delta_Phi^2(k_n)/(L^3 k_n^3).
	 *
	 * Here k_phys = k_code*k1Mpc.  The powers of k1Mpc in the dimensional
	 * volume and in k_phys^3 cancel, leaving k1Mpc only in the tilt.  Keeping
	 * this conversion here prevents continuum power, volumed modes and FFT
	 * coefficients from acquiring separate normalisation formulae.
	 */
	inline double primordialPhiDimensionlessPower(const double kCode,
	                                              const double k1Mpc)
	{
		if (!(kCode > 0.0) || !(k1Mpc > 0.0))
			return 0.0;
		const double physicalToPivot = kCode*k1Mpc/primordialPivotMpc;
		return phiFromCurvatureSquared*primordialScalarAmplitude
		     * std::pow(physicalToPivot, primordialScalarIndex - 1.0);
	}

	inline double primordialPhiBoxNormalization(const double boxLength,
	                                            const double k1Mpc)
	{
		if (!(boxLength > 0.0) || !(k1Mpc > 0.0))
			return 0.0;
		return std::sqrt(primordialScalarAmplitude*phiFromCurvatureSquared
		                 *2.0*M_PI*M_PI/(boxLength*boxLength*boxLength))
		     *std::pow(k1Mpc/primordialPivotMpc, primordialHalfTilt);
	}

	inline double primordialPhiBoxAmplitude(const double kCode,
	                                        const double boxLength,
	                                        const double k1Mpc)
	{
		if (!(kCode > 0.0))
			return 0.0;
		return primordialPhiBoxNormalization(boxLength, k1Mpc)
		     * std::pow(kCode, primordialKExponent);
	}

	struct Transfer
	{
		double value;
		double derivative;
	};

	struct TableView
	{
		const double *psi = nullptr;
		const double *psiPrimeX = nullptr;
	};

	struct Integrals
	{
		double ic = 0.0;
		double is = 0.0;
	};

	inline constexpr size_t tableBytes()
	{
		return 2*tableSize*sizeof(double);
	}

	/* Radiation-era Newtonian-potential transfer and its x derivative,
	 * x=k eta/sqrt(3). */
	inline double phi(const double x)
	{
		if (std::abs(x) < 1.e-3)
		{
			const double x2 = x*x;
			return 1.0 - x2/10.0 + x2*x2/280.0
			       - x2*x2*x2/15120.0;
		}
		return 3.0*(std::sin(x) - x*std::cos(x))/(x*x*x);
	}

	inline double phiPrime(const double x)
	{
		if (std::abs(x) < 1.e-3)
		{
			const double x2 = x*x;
			return -x/5.0 + x*x2/70.0 - x*x2*x2/2520.0;
		}
		const double x2 = x*x;
		return 3.0*((x2 - 3.0)*std::sin(x) + 3.0*x*std::cos(x))/(x2*x2);
	}

	inline double phiPrimeOverX(const double x)
	{
		if (std::abs(x) < 1.e-2)
		{
			const double x2 = x*x;
			return -0.2 + x2/70.0 - x2*x2/2520.0;
		}
		return phiPrime(x)/x;
	}

	/* B.38 after rescaling to the conformal field psi=R delta-theta:
	 *
	 *   u(x) = cos(sqrt(3)x)[-1/2-Is(x)]
	 *        + sin(sqrt(3)x) Ic(x),
	 *
	 * where psi_k=(R Theta'/Hcal) Phi_k(0) u and
	 * Ic,s are the Green-function integrals of S=-4 Phi_x/x.
	 */
	inline void integralDerivatives(const double x, double &icPrime,
	                                double &isPrime)
	{
		const double source = -4.0*phiPrimeOverX(x);
		const double phase = sqrtThree*x;
		icPrime = std::cos(phase)*source/sqrtThree;
		isPrime = std::sin(phase)*source/sqrtThree;
	}

	/* Advance the rescaled B.38 integrals from x to target.  Keeping x and
	 * the integrals between calls lets writeTable traverse the interval once. */
	inline void advanceIntegrals(double &x, const double target,
	                             Integrals &integrals)
	{
		while (x < target)
		{
			const double h = std::min(integrationStep, target - x);
			double ic0, is0, icHalf, isHalf, ic1, is1;
			integralDerivatives(x, ic0, is0);
			integralDerivatives(x + 0.5*h, icHalf, isHalf);
			integralDerivatives(x + h, ic1, is1);
			integrals.ic += h*(ic0 + 4.0*icHalf + ic1)/6.0;
			integrals.is += h*(is0 + 4.0*isHalf + is1)/6.0;
			x += h;
		}
	}

	inline Transfer transferFromIntegrals(const double x, const double ic,
	                                      const double is)
	{
		const double phase = sqrtThree*x;
		const double sine = std::sin(phase);
		const double cosine = std::cos(phase);
		const double cosineCoefficient = -0.5 - is;
		return {
			cosine*cosineCoefficient + sine*ic,
			-sqrtThree*sine*cosineCoefficient + sqrtThree*cosine*ic
		};
	}

	inline bool writeTable(const char *path)
	{
		std::ofstream output(path);
		if (!output)
			return false;

		output << "# eta_k psi_transfer dpsi_transfer_deta_k Ic Is\n";
		output << std::setprecision(17);

		double x = 0.0;
		Integrals integrals;
		for (size_t index = 0; index < tableSize; ++index)
		{
			const double target = tableMinimum + tableStep*index;
			advanceIntegrals(x, target, integrals);

			const Transfer value = transferFromIntegrals(
				target, integrals.ic, integrals.is);
			output << target << ' ' << value.value << ' ' << value.derivative
			       << ' ' << integrals.ic << ' ' << integrals.is << '\n';
		}
		return bool(output);
	}

	inline bool loadTable(const char *path, double *storage,
	                     const size_t storageBytes)
	{
		if (storage == nullptr || storageBytes < tableBytes())
			return false;

		std::ifstream input(path);
		if (!input)
			return false;

		double *psi = storage;
		double *psiPrimeX = storage + tableSize;
		std::string line;
		size_t index = 0;
		while (index < tableSize && std::getline(input, line))
		{
			if (line.empty() || line[0] == '#')
				continue;
			std::istringstream row(line);
			double x, value, derivative;
			if (!(row >> x >> value >> derivative))
				return false;
			const double expected = tableMinimum + tableStep*index;
			if (std::abs(x - expected) > 1.e-10)
				return false;
			psi[index] = value;
			psiPrimeX[index] = derivative;
			++index;
		}
		return index == tableSize;
	}

	inline Transfer smallXTransfer(const double x)
	{
		/* Series obtained from u_xx+3u=-4 Phi_x/x and u(0)=-1/2. */
		constexpr double a2 = 23.0/20.0;
		constexpr double a4 = -491.0/1680.0;
		constexpr double a6 = 4427.0/151200.0;
		const double x2 = x*x;
		return {
			-0.5 + a2*x2 + a4*x2*x2 + a6*x2*x2*x2,
			2.0*a2*x + 4.0*a4*x*x2 + 6.0*a6*x*x2*x2
		};
	}

	inline Transfer largeXTransfer(const double x)
	{
		/* B.53: sqrt(3) log[(sqrt(3)+1)/(sqrt(3)-1)] - 3/2. */
		const double amplitude = sqrtThree
			*std::log((sqrtThree + 1.0)/(sqrtThree - 1.0)) - 1.5;
		const double phase = sqrtThree*x;
		return {
			-amplitude*std::cos(phase),
			amplitude*sqrtThree*std::sin(phase)
		};
	}

	inline Transfer matchedLargeXTransfer(const double x,
	                                     const Transfer edge)
	{
		Transfer result = largeXTransfer(x);
		const Transfer asymptoticAtEdge = largeXTransfer(tableMaximum);
		const double deltaValue = edge.value - asymptoticAtEdge.value;
		const double deltaDerivative = edge.derivative
		                             - asymptoticAtEdge.derivative;
		const double relativePhase = sqrtThree*(x - tableMaximum);
		const double a = deltaValue;
		const double b = (deltaDerivative + 3.0*a/tableMaximum)/sqrtThree;
		const double cosine = std::cos(relativePhase);
		const double sine = std::sin(relativePhase);
		const double envelope = std::pow(tableMaximum/x, 3.0);
		const double oscillation = a*cosine + b*sine;
		result.value += envelope*oscillation;
		result.derivative += envelope*(sqrtThree*(-a*sine + b*cosine)
		                              - 3.0*oscillation/x);
		return result;
	}

	inline Transfer psi(const double x, const TableView table)
	{
		if (x < tableMinimum)
			return smallXTransfer(x);
		if (x > tableMaximum)
		{
			if (table.psi != nullptr && table.psiPrimeX != nullptr)
				return matchedLargeXTransfer(
					x, {table.psi[tableSize-1], table.psiPrimeX[tableSize-1]});
			return largeXTransfer(x);
		}
		if (table.psi == nullptr || table.psiPrimeX == nullptr)
			return {0.0, 0.0};

		const double position = (x - tableMinimum)/tableStep;
		const size_t lower = std::min(static_cast<size_t>(position), tableSize - 1);
		if (lower == tableSize - 1)
			return {table.psi[lower], table.psiPrimeX[lower]};
		/* Cubic Hermite interpolation uses the tabulated derivative as well as
		 * the value.  Thus the returned derivative is exactly the derivative
		 * of the interpolated transfer, rather than a separate interpolation. */
		const double t = position - lower;
		const double t2 = t*t;
		const double t3 = t2*t;
		const double y0 = table.psi[lower];
		const double y1 = table.psi[lower+1];
		const double d0 = table.psiPrimeX[lower];
		const double d1 = table.psiPrimeX[lower+1];
		const double value = (2.0*t3 - 3.0*t2 + 1.0)*y0
		                   + (t3 - 2.0*t2 + t)*tableStep*d0
		                   + (-2.0*t3 + 3.0*t2)*y1
		                   + (t3 - t2)*tableStep*d1;
		const double derivative = ((6.0*t2 - 6.0*t)*y0
		                         + (3.0*t2 - 4.0*t + 1.0)*tableStep*d0
		                         + (-6.0*t2 + 6.0*t)*y1
		                         + (3.0*t2 - 2.0*t)*tableStep*d1)/tableStep;
		return {value, derivative};
	}

	/* Exact B.38 values at a sorted list of wave numbers.  This is used only
	 * to initialise the optional radial diagnostic/evolution arrays; momConf
	 * uses the fixed table above directly. */
	inline std::vector<Transfer> radialTransfers(
		const std::vector<double> &waveNumbers, const double eta)
	{
		std::vector<Transfer> result(waveNumbers.size(), {-0.5, 0.0});
		if (waveNumbers.empty() || eta <= 0.0)
			return result;

		double integrationX = 0.0;
		Integrals integrals;
		Transfer edge {-0.5, 0.0};
		bool haveEdge = false;
		for (size_t mode = 0; mode < waveNumbers.size(); ++mode)
		{
			const double x = waveNumbers[mode]*eta/sqrtThree;
			if (x < tableMinimum)
			{
				result[mode] = smallXTransfer(x);
				continue;
			}
			if (!haveEdge)
			{
				advanceIntegrals(integrationX, std::min(x, tableMaximum), integrals);
				if (integrationX >= tableMaximum)
				{
					edge = transferFromIntegrals(
						tableMaximum, integrals.ic, integrals.is);
					haveEdge = true;
				}
			}
			if (x <= tableMaximum)
				result[mode] = transferFromIntegrals(x, integrals.ic, integrals.is);
			else
				result[mode] = matchedLargeXTransfer(x, edge);
		}
		return result;
	}

	/* Range form for evenly spaced linear modes.  It avoids allocating a second
	 * array merely to hold the wave numbers. */
	inline std::vector<Transfer> radialTransfers(
		const double firstWaveNumber, const double waveNumberStep,
		const size_t count, const double eta)
	{
		std::vector<Transfer> result(count, {-0.5, 0.0});
		if (count == 0 || eta <= 0.0)
			return result;

		double integrationX = 0.0;
		Integrals integrals;
		Transfer edge {-0.5, 0.0};
		bool haveEdge = false;
		for (size_t mode = 0; mode < count; ++mode)
		{
			const double waveNumber = firstWaveNumber + waveNumberStep*double(mode);
			const double x = waveNumber*eta/sqrtThree;
			if (x < tableMinimum)
			{
				result[mode] = smallXTransfer(x);
				continue;
			}
			if (!haveEdge)
			{
				advanceIntegrals(integrationX, std::min(x, tableMaximum), integrals);
				if (integrationX >= tableMaximum)
				{
					edge = transferFromIntegrals(
						tableMaximum, integrals.ic, integrals.is);
					haveEdge = true;
				}
			}
			if (x <= tableMaximum)
				result[mode] = transferFromIntegrals(x, integrals.ic, integrals.is);
			else
				result[mode] = matchedLargeXTransfer(x, edge);
		}
		return result;
	}
}

#endif
