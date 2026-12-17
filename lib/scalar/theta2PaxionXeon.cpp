#include <complex>

#include "scalar/scalarField.h"

using namespace std;

template<typename Float>
void	th2PaxionXeon (Scalar *sField)
{
	/*
	 * Convert any real-axion representation to the paxion envelope.  The
	 * extracted carrier is the homogeneous rest-mass phase Omega_0, not the
	 * k-dependent relativistic phase.  At the conversion time its arbitrary
	 * integration constant is chosen so that Omega_0=0.
	 */

		const size_t NG = sField->getNg();
		const size_t V  = sField->Size();
		const size_t S  = sField->Surf();

		double mA    = sField->AxionMass();
		double R     = (*sField->RV());
		double ct    = (*sField->zV());
		double Hconf = sField->BckGnd()->Rp(ct);
		double mR    = mA*R;

		Float sqcms1 = (Float) sqrt(0.5*mR);
		Float sqcms2 = (Float) sqrt(2.0*mR);
		/* zeta=(m_a R)'/[2(m_a R)^2]. */
		Float adiab  = (Float) (sField->BckGnd()->DlogMARDlogct(ct)/(2.0*ct*mR));
		Float *cfield = static_cast<Float*> (sField->mStart());
		Float *cveloc = static_cast<Float*> (sField->vCpu());

		constexpr double twopi = 2.0*M_PI;
		const bool conformal = sField->Conformal();
		const double thetaOffset = double(sField->ThetaShift())*M_PI;
		// 1. Find the physical mean angle, irrespective of representation.
		long double local_sum_theta = 0.0L;

		#pragma omp parallel for reduction(+:local_sum_theta) schedule(static)
		for (size_t lpc = 0; lpc < V; lpc++)
			local_sum_theta += conformal
				? (long double)cfield[lpc]/(long double)R+(long double)thetaOffset
				: (long double)cfield[lpc]+(long double)thetaOffset;

		unsigned long long local_count = (unsigned long long) V;
		long double global_sum_theta = 0.0L;
		unsigned long long global_count = 0;

		MPI_Allreduce(&local_sum_theta, &global_sum_theta,
                  1, MPI_LONG_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

		MPI_Allreduce(&local_count, &global_count,
					1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

		long double mean_theta = global_sum_theta / (long double) global_count;

		long long N = llround(mean_theta / (long double)twopi);

		LogMsg(VERB_NORMAL,"[thpX] N calculated %ld",N);

		// 3. Express every site as Psi=R(Theta-2*pi*N), then convert.
		const Float vacuum = (Float)(twopi*(long double)N);
		const Float offset = (Float)thetaOffset;
		const Float Rf = (Float)R;
		const Float Hf = (Float)Hconf;

		#pragma omp parallel for default(shared) schedule(static)
		for (size_t lpc = 0; lpc < V; lpc++)
		{
			Float psi, psip;
			if (conformal)
			{
				const Float branch = offset-vacuum;
				psi = cfield[lpc]+Rf*branch;
				psip = cveloc[lpc]+Hf*Rf*branch;
			}
			else
			{
				const Float q = cfield[lpc]+offset-vacuum;
				psi = Rf*q;
				psip = Rf*(cveloc[lpc]+Hf*q);
			}

			cfield[lpc] = psi * sqcms1;
			cveloc[lpc] = psip / sqcms2 + cfield[lpc] * adiab;
		}

		sField->setConformal(true);
		sField->setThetaShift(0);

	/* Paxion velocity will be Ghosted! */
	memmove(static_cast<char*>(sField->vCpu())+NG*S*sField->Precision(),sField->vCpu(),V*sField->Precision());
}

void th2PaxionXeon(Scalar *axionField)
{
	if (axionField->Precision()==FIELD_SINGLE)
		th2PaxionXeon<float>(axionField);
	else
		th2PaxionXeon<double>(axionField);
}
