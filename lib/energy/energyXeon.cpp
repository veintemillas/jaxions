#include<cstdio>
#include<cmath>
#include"scalar/scalarField.h"
#include"scalar/folder.h"
#include"enum-field.h"
#include"comms/comms.h"
//#include"scalar/varNQCD.h"

#include "utils/triSimd.h"
#include "utils/parse.h"

#define opCode_P(x,y,...) x ## _ ## y (__VA_ARGS__)
#define opCode_N(x,y,...) opCode_P(x, y, __VA_ARGS__)
#define opCode(x,...) opCode_N(_PREFIX_, x, __VA_ARGS__)

#include <immintrin.h>


#if	defined(__AVX512F__)
	#define	Align 64
	#define	_PREFIX_ _mm512
#else
	#if not defined(__AVX__) and not defined(__AVX2__)
		#define	Align 16
		#define	_PREFIX_ _mm
	#else
		#define	Align 32
		#define	_PREFIX_ _mm256
	#endif
#endif

#ifdef USE_2DCYL
template<typename Float, const VqcdType VQcd, const EnType emask>
static void energyKernelXeon2DcylTyped(const Float * __restrict__ m,
				       const Float * __restrict__ v,
				       Float * __restrict__ m2,
				       PropParms ppar, Scalar *fieldo,
				       double * __restrict__ eRes,
				       const double shift)
{
	const size_t NN = ppar.Ng;
	const size_t Nx = ppar.Lx;
	const size_t Nz = ppar.Lz;
	const size_t Tz = ppar.Tz;
	const size_t Sf = Nx;
	const size_t Vo = ppar.Vo;
	const size_t Vf = ppar.Vf;
	const size_t Vt = ppar.Vt;

	const double R      = ppar.R;
	const double o2     = ppar.ood2a/(R*R);
	const double aMass2 = ppar.massA2/(R*R);
	const double LL     = ppar.lambda/(R*R);
	const double Rpct   = ppar.Rpp;
	const double iR2    = 1.0/(R*R);
	const double iz     = 1.0/R;
	const double iz2    = iz*iz;
	const double zQ     = aMass2*R*R;
	const double lZ     = 0.25*LL*R*R;

	const char *strdaa = static_cast<const char *>(fieldo->sData());
	const size_t localR0 = static_cast<size_t>(commRank())*Nz;
	const double totalSites = static_cast<double>(fieldo->TotalSize());
	/* For the nearest-neighbour cylindrical operator the axis row is
	 * self-adjoint with the discrete volume weight w(0)=1/8, w(r)=r.
	 * Higher-order axis closures currently have no compatible diagonal
	 * weight, so retain their previous continuum-point weight w(0)=0. */
	const double axisWeight = (NN == 1) ? 0.125 : 0.0;
	const double weightTot = (static_cast<double>(Nx) - 0.5)*
		(0.5*static_cast<double>(Tz)*static_cast<double>(Tz - 1) + axisWeight);
	const double weightNorm = (weightTot > 0.0) ? totalSites/weightTot : 0.0;

	double Vrho = 0., Vth = 0., Krho = 0., Kth = 0., Gxrho = 0., Gxth = 0., Gyrho = 0., Gyth = 0., Gzrho = 0., Gzth = 0.;
	double VrhoM = 0., VthM = 0., KrhoM = 0., KthM = 0., GxrhoM = 0., GxthM = 0., GyrhoM = 0., GythM = 0., GzrhoM = 0., GzthM = 0.;
	double Rrho = 0., RrhoM = 0., nummask = 0.;

	auto loadPhi = [=](const size_t idx, double &re, double &im) {
		const size_t i2 = idx << 1;
		re = static_cast<double>(m[i2]);
		im = static_cast<double>(m[i2 + 1]);
	};

	auto phaseGrad = [](const double re, const double im, const double dre, const double dim,
			    double &grho, double &gtheta) {
		const double mod2 = re*re + im*im;
		if (mod2 == 0.0) {
			grho = 0.0;
			gtheta = 0.0;
			return;
		}
		grho   = (dre*re + dim*im)/mod2;
		gtheta = (dre*im - dim*re)/mod2;
	};

	#pragma omp parallel for schedule(static) reduction(+:Vrho,Vth,Krho,Kth,Gxrho,Gxth,Gyrho,Gyth,Gzrho,Gzth,VrhoM,VthM,KrhoM,KthM,GxrhoM,GxthM,GyrhoM,GythM,GzrhoM,GzthM,Rrho,RrhoM,nummask)
	for (size_t idx = Vo; idx < Vf; idx++) {
		const size_t local = idx - NN*Sf;
		const size_t rLoc = local/Nx;
		const size_t x = local - rLoc*Nx;
		const size_t rGlob = localR0 + rLoc;
		const double radialWeight = (rGlob == 0) ? axisWeight : static_cast<double>(rGlob);
		/* z=0 is a reflection plane.  The even (real) field has
		 * L(0,1)=2 L(1,0), hence the endpoint quadrature weight is 1/2. */
		const double zWeight = (x == 0) ? 0.5 : 1.0;
		const double weight = radialWeight*zWeight;

		const bool masked = (emask & EN_MASK) && (strdaa != nullptr) && (strdaa[local] & STRING_MASK);
		if ((emask == EN_MASK) && !masked)
			continue;
		if ((emask == EN_MAPMASK) && !masked) {
			m2[local] = 0;
			m2[local + Vt] = 0;
			continue;
		}

		double re, im;
		loadPhi(idx, re, im);
		const double fieldMod2 = re*re + im*im;
		const bool exactCore = (fieldMod2 == 0.0);

		double gxrho = 0.0, gxth = 0.0;
		double gzrhoW = 0.0, gzthW = 0.0;
		double gxrhoDirect = 0.0, gzrhoWDirect = 0.0;

		for (size_t nv = 1; nv <= NN; nv++) {
			const double lapC = ppar.PC[nv - 1];
			double reMx, imMx, rePx, imPx;
			if (x < nv) {
				const size_t xRef = nv - x;
				loadPhi(idx - x + xRef, reMx, imMx);
				imMx = -imMx;
			} else {
				loadPhi(idx - nv, reMx, imMx);
			}

			if (x + nv < Nx) {
				loadPhi(idx + nv, rePx, imPx);
			} else {
				rePx = re;
				imPx = im;
			}

			double rgp, thp, rgm, thm;
			phaseGrad(re, im, rePx - re, imPx - im, rgp, thp);
			phaseGrad(re, im, re - reMx, im - imMx, rgm, thm);
			gxrho += lapC*(rgp*rgp + rgm*rgm);
			gxth  += lapC*(thp*thp + thm*thm);
			if (exactCore)
				gxrhoDirect += lapC*((rePx-re)*(rePx-re) + (imPx-im)*(imPx-im) +
				                         (re-reMx)*(re-reMx) + (im-imMx)*(im-imMx));

			double rePr, imPr, reMr, imMr;
			if (rGlob + nv < Tz) {
				loadPhi(idx + nv*Sf, rePr, imPr);
			} else {
				const size_t rhoRef = 2*Tz - 1 - (rGlob + nv);
				if (rhoRef >= localR0 && rhoRef < localR0 + Nz)
					loadPhi(NN*Sf + (rhoRef - localR0)*Nx + x, rePr, imPr);
				else {
					rePr = re;
					imPr = im;
				}
			}

			if (rGlob >= nv) {
				loadPhi(idx - nv*Sf, reMr, imMr);
			} else {
				loadPhi(idx - rLoc*Sf + (nv - rGlob)*Sf, reMr, imMr);
			}

			phaseGrad(re, im, rePr - re, imPr - im, rgp, thp);
			phaseGrad(re, im, re - reMr, im - imMr, rgm, thm);
			const double tP = lapC*(rgp*rgp);
			const double aP = lapC*(thp*thp);
			const double tM = lapC*(rgm*rgm);
			const double aM = lapC*(thm*thm);
			const double fP = (rGlob + nv < Tz) ? (static_cast<double>(rGlob) + 0.5*static_cast<double>(nv)) : 0.0;
			const double fM = (rGlob >= nv) ? (static_cast<double>(rGlob) - 0.5*static_cast<double>(nv)) : 0.0;
			gzrhoW += fP*tP + fM*tM;
			gzthW  += fP*aP + fM*aM;
			if (exactCore)
				gzrhoWDirect += lapC*(fP*((rePr-re)*(rePr-re) + (imPr-im)*(imPr-im)) +
				                          fM*((re-reMr)*(re-reMr) + (im-imMr)*(im-imMr)));
		}

		const size_t v2 = (idx - NN*Sf) << 1;
		const double vre = static_cast<double>(v[v2]);
		const double vim = static_cast<double>(v[v2 + 1]);
		double vrho, vtheta;
		phaseGrad(re, im, vre, vim, vrho, vtheta);
		vtheta -= Rpct*iz;
		const double krhoDirect = exactCore ? vre*vre + vim*vim : 0.0;

		const double mod = fieldMod2*iz2;
		const double tGxrho = mod*gxrho + iz2*gxrhoDirect;
		const double tGxth  = mod*gxth;
		const double tGzrhoW = mod*gzrhoW + iz2*gzrhoWDirect;
		const double tGzthW  = mod*gzthW;
		const double tKrho  = mod*vrho*vrho + iz2*krhoDirect;
		const double tKth   = mod*vtheta*vtheta;

		const double sre = re - shift;
		const double sim = im;
		const double smod2 = sre*sre + sim*sim;
		const double rho2 = smod2*iz2;
		const double rho = std::sqrt(rho2);

		double pq;
		switch (VQcd & V_PQ) {
			case V_PQ2:
				pq = (rho2*rho2 - 1.0)*(rho2*rho2 - 1.0);
			break;
			case V_PQ3:
			{
				const double pq1 = (rho2 - 1.0)*(rho2 - 1.0);
				const double pq3 = 4.0*(rho - 1.0)*(rho - 1.0);
				pq = (rho2 >= 1.0) ? pq3 : pq1;
			}
			break;
			default:
			case V_PQ1:
				pq = (rho2 - 1.0)*(rho2 - 1.0);
			break;
		}

		double qcd = 0.0;
		if (smod2 > 0.0) {
			switch (VQcd & V_QCD) {
				case V_QCDV:
					qcd = 0.5*((1.0 - sre*iz)*(1.0 - sre*iz) + (sim*iz)*(sim*iz));
				break;
				case V_QCD2:
					qcd = 0.5*(1.0 - (sim*sim)/smod2);
				break;
				case V_QCD1:
				case V_QCDC:
					qcd = 1.0 - sim/std::sqrt(smod2);
				break;
				default:
				case V_QCDL:
				case V_QCD0:
					qcd = 0.0;
				break;
			}
		}

		if (emask & EN_MAP) {
			const double mapWeight = (emask == EN_MAPMASK) ? (masked ? weight : 0.0) : weight;
			m2[local]      = static_cast<Float>(mapWeight*(0.5*iR2*tKth + o2*tGxth + zQ*qcd) + o2*zWeight*tGzthW);
			m2[local + Vt] = static_cast<Float>(mapWeight*(0.5*iR2*tKrho + o2*tGxrho + lZ*pq) + o2*zWeight*tGzrhoW);
		}

		if (emask & EN_ENE) {
			const double w = weight*weightNorm;
			Gxrho += w*tGxrho; Gxth += w*tGxth;
			Gzrho += weightNorm*zWeight*tGzrhoW; Gzth += weightNorm*zWeight*tGzthW;
			Vrho  += w*pq;     Vth  += w*qcd;
			Krho  += w*tKrho;  Kth  += w*tKth;
			Rrho  += w*rho;
		}

		if ((emask & EN_MASK) && masked) {
			const double w = weight;
			GxrhoM += w*tGxrho; GxthM += w*tGxth;
			GzrhoM += zWeight*tGzrhoW; GzthM += zWeight*tGzthW;
			VrhoM  += w*pq;     VthM  += w*qcd;
			KrhoM  += w*tKrho;  KthM  += w*tKth;
			RrhoM  += w*rho;
			nummask += w;
		}
	}

	eRes[RH_GRX] = Gxrho*o2;
	eRes[TH_GRX] = Gxth *o2;
	eRes[RH_GRY] = Gyrho*o2;
	eRes[TH_GRY] = Gyth *o2;
	eRes[RH_GRZ] = Gzrho*o2;
	eRes[TH_GRZ] = Gzth *o2;
	eRes[RH_POT] = Vrho *lZ;
	eRes[TH_POT] = Vth  *zQ;
	eRes[RH_KIN] = Krho *.5*iR2;
	eRes[TH_KIN] = Kth  *.5*iR2;
	eRes[RH_RHO] = Rrho;

	eRes[RH_GRXM] = GxrhoM*o2;
	eRes[TH_GRXM] = GxthM *o2;
	eRes[RH_GRYM] = GyrhoM*o2;
	eRes[TH_GRYM] = GythM *o2;
	eRes[RH_GRZM] = GzrhoM*o2;
	eRes[TH_GRZM] = GzthM *o2;
	eRes[RH_POTM] = VrhoM *lZ;
	eRes[TH_POTM] = VthM  *zQ;
	eRes[RH_KINM] = KrhoM *.5*iR2;
	eRes[TH_KINM] = KthM  *.5*iR2;
	eRes[RH_RHOM] = RrhoM;
	eRes[MM_NUMM] = nummask;
}

template<const VqcdType VQcd, const EnType emask>
static void energyKernelXeon2Dcyl(const void * __restrict__ m_, const void * __restrict__ v_,
				  void * __restrict__ m2_, PropParms ppar, Scalar *fieldo,
				  void * __restrict__ eRes_, const double shift)
{
	if (fieldo->Precision() == FIELD_DOUBLE)
		energyKernelXeon2DcylTyped<double,VQcd,emask>(
			static_cast<const double *>(m_), static_cast<const double *>(v_),
			static_cast<double *>(m2_), ppar, fieldo, static_cast<double *>(eRes_), shift);
	else
		energyKernelXeon2DcylTyped<float,VQcd,emask>(
			static_cast<const float *>(m_), static_cast<const float *>(v_),
			static_cast<float *>(m2_), ppar, fieldo, static_cast<double *>(eRes_), shift);
}
#endif

template<const VqcdType VQcd, const EnType emask>
void	energyKernelXeon(const void * __restrict__ m_, const void * __restrict__ v_, void * __restrict__ m2_, PropParms ppar, Scalar *fieldo, void * __restrict__ eRes_, const double shift)
{

	FieldPrecision precision = fieldo->Precision();
	char *strdaa = static_cast<char *>(static_cast<void *>(fieldo->sData()));

	/* computes physical energies, not comoving*/

	const size_t NN     = ppar.Ng;
 	const size_t Lx     = ppar.Lx;
	const size_t Lz     = ppar.Lz;
 	const double R      = ppar.R;
 	const double o2     = ppar.ood2a /R/R;
 	const double aMass2 = ppar.massA2/R/R;
 	const double LL     = ppar.lambda/R/R;
 	const double Rpct   = ppar.Rpp;
	const size_t Vo     = ppar.Vo;
	const size_t Vf     = ppar.Vf;
	const size_t Vt     = ppar.Vt;
	const size_t iR2    = 1./R/R;

	const size_t Sf = Lx*Lx;

LogMsg(VERB_PARANOID,"Sf %d Vt %d NN %d", Sf, Vt, NN);LogFlush();

	if (precision == FIELD_DOUBLE)
	{
#if	defined(__AVX512F__)
	#define	_MData_ __m512d
	#define	step 4
#elif	defined(__AVX__)
	#define	_MData_ __m256d
	#define	step 2
#else
	#define	_MData_ __m128d
	#define	step 1
#endif
		double	Vrho = 0., Vth = 0., Krho = 0., Kth = 0., Gxrho = 0., Gxth = 0., Gyrho = 0., Gyth = 0., Gzrho = 0., Gzth = 0.;
		double	VrhoM = 0., VthM = 0., KrhoM = 0., KthM = 0., GxrhoM = 0., GxthM = 0., GyrhoM = 0., GythM = 0., GzrhoM = 0., GzthM = 0.;
		double	Rrho  = 0., RrhoM=0., nummask = 0.;

		const double * __restrict__ m	= (const double * __restrict__) __builtin_assume_aligned (m_,  Align);
		const double * __restrict__ v	= (const double * __restrict__) __builtin_assume_aligned (v_,  Align);
		      double * __restrict__ m2	= (      double * __restrict__) __builtin_assume_aligned (m2_, Align);

		double * __restrict__ eRes	= (double * __restrict__) eRes_;

		const double zR  = R;
		const double iz  = 1./zR;
		const double iz2 = iz*iz;
		//const double zQ = 9.*pow(zR, nQcd+2.);
		const double zQ = aMass2*zR*zR;
		const double lZ = 0.25*LL*zR*zR;
#if	defined(__AVX512F__)
		const size_t XC = (Lx<<2);
		const size_t YC = (Lx>>2);

		const double    __attribute__((aligned(Align))) cjgAux[8] = { 1.,-1., 1.,-1., 1.,-1., 1.,-1. };
		const double    __attribute__((aligned(Align))) QCD2Aux[8]= { 1., 0., 1., 0., 1., 0., 1., 0. };
		const double    __attribute__((aligned(Align))) ivZAux[8] = { iz, 0., iz, 0., iz, 0., iz, 0. };	// Only real part
		const double    __attribute__((aligned(Align))) shfAux[8] = {shift, 0., shift, 0., shift, 0., shift, 0. };
		const double    __attribute__((aligned(Align))) lzQAux[8] = { lZ, zQ, lZ, zQ, lZ, zQ, lZ, zQ };
		const long long __attribute__((aligned(Align))) shfRg[8]  = {6, 7, 0, 1, 2, 3, 4, 5 };
		const long long __attribute__((aligned(Align))) shfLf[8]  = {2, 3, 4, 5, 6, 7, 0, 1 };

		const auto vShRg = opCode(load_si512, shfRg);
		const auto vShLf = opCode(load_si512, shfLf);
#elif	defined(__AVX__)
		const size_t XC = (Lx<<1);
		const size_t YC = (Lx>>1);

		const double __attribute__((aligned(Align))) cjgAux[4] = { 1.,-1., 1.,-1. };
		const double __attribute__((aligned(Align))) QCD2Aux[4]= { 1., 0., 1., 0. };
		const double __attribute__((aligned(Align))) ivZAux[4] = { iz, 0., iz, 0. };	// Only real part
		const double __attribute__((aligned(Align))) shfAux[4] = {shift, 0., shift, 0. };
		const double __attribute__((aligned(Align))) lzQAux[4] = { lZ, zQ, lZ, zQ };
#else
		const size_t XC = Lx;
		const size_t YC = Lx;

		const double __attribute__((aligned(Align))) cjgAux[2] = { 1.,-1. };
		const double __attribute__((aligned(Align))) QCD2Aux[2]= { 1., 0. };
		const double __attribute__((aligned(Align))) ivZAux[2] = { iz, 0. };	// Only real part
		const double __attribute__((aligned(Align))) shfAux[2] = {shift, 0.};
		const double __attribute__((aligned(Align))) lzQAux[2] = { lZ, zQ };

#endif
		const _MData_ cjg  = opCode(load_pd, cjgAux);
		const _MData_ ivZ  = opCode(load_pd, ivZAux);
		const _MData_ shVc = opCode(load_pd, shfAux);
		const _MData_ pVec = opCode(load_pd, lzQAux);
		const _MData_ one  = opCode(set1_pd, 1.0);
		const _MData_ hVec = opCode(set1_pd, 0.5);
		const _MData_ ivZ2 = opCode(set1_pd, iz2);
		const _MData_ oVec = opCode(set1_pd, o2);
		//for VQCD2
		const _MData_ qcd2 = opCode(load_pd, QCD2Aux);
		const _MData_ iiiZ = opCode(set1_pd, iz);

		#pragma omp parallel default(shared)
		{
			_MData_ mel, vel, mPx, mMx, mPy, mMy, mPz, mMz, mdv, mod, mTp;
			_MData_ Grx, Gry, Grz, tGx, tGy, tGz, tVp, tKp, mCg, mSg;
			_MData_ Mask, Frho;

			double tmpS[2*step] __attribute__((aligned(Align)));

			#pragma omp for schedule(static) reduction(+:Vrho,Vth,Krho,Kth,Gxrho,Gxth,Gyrho,Gyth,Gzrho,Gzth,VrhoM,VthM,KrhoM,KthM,GxrhoM,GxthM,GyrhoM,GythM,GzrhoM,GzthM,Rrho)
			for (size_t idx = Vo; idx < Vf; idx += step)
			{
				size_t X[3], idxPx, idxMx, idxPy, idxMy, idxPz, idxMz, idxP0, idxV0;

				{
					size_t tmi = idx/XC;

					X[2] = tmi/YC;
					X[1] = tmi - X[2]*YC;
					X[0] = idx - tmi*XC;
					X[2] -= NN; // remove ghosts
				}

				idxPz = ((idx+Sf) << 1);
				idxMz = ((idx-Sf) << 1);
				idxP0 = (idx << 1);
				idxV0 = (idx - NN*Sf) << 1;

				mel = opCode(load_pd, &m[idxP0]); //Carga m con shift

// Prepare mask in m2 (only if m2 contains the mask in complex notation)
// counter to check if some of the entries of the vector is in the mask
				size_t ups = 0;
				if (emask & EN_MASK){

					#pragma unroll
					for (int ih=0; ih<step; ih++){
						unsigned long long iNx   = (X[0]/step + (X[1]+ih*YC)*Lx + X[2]*Sf);
						if (strdaa[iNx] & STRING_MASK)
						{
							ups += 1;}
					}
					// If required prepare mask
					if (ups > 0)
					{
						#pragma unroll
							for (int ih=0; ih<step; ih++){
							unsigned long long iNx   = (X[0]/step + (X[1]+ih*YC)*Lx + X[2]*Sf);
							if (strdaa[iNx] & STRING_MASK){
								tmpS[(ih<<1)+1] = 1.0; // imag part
								tmpS[(ih<<1)]   = 1.0; // real part
							} else {
								tmpS[(ih<<1)+1] = 0.0; // imag part
								tmpS[(ih<<1)]   = 0.0; // real part
							}
						}
						Mask = opCode(load_pd, tmpS);
						nummask += (double) ups;
					}

					// If only masked energy required there is nothing else to do
					if ( (ups == 0) && (emask == EN_MASK) )
						continue;
					// If map of masked energy ; setm2 to 0 and leave;
					if ( (ups == 0) && (emask == EN_MAPMASK) ) {
						#pragma unroll
						for (int ih=0; ih<step; ih++) {
							unsigned long long iNx   = (X[0]/step + (X[1]+ih*YC)*Lx + X[2]*Sf);
							m2[iNx]    = 0;  m2[iNx+Vt] = 0;   // theta and Rho field
						}
						continue;
					}
				}

				if (X[0] == XC-step)
					idxPx = ((idx - XC + step) << 1);
				else
					idxPx = ((idx + step) << 1);

				if (X[0] == 0)
					idxMx = ((idx + XC - step) << 1);
				else
					idxMx = ((idx - step) << 1);

				if (X[1] == 0)
				{
					idxMy = ((idx + Sf - XC) << 1);
					idxPy = ((idx + XC) << 1);

					mPy = opCode(sub_pd, opCode(load_pd, &m[idxPy]), mel);
#if	defined(__AVX512F__)
					mMy = opCode(sub_pd, mel, opCode(permutexvar_pd, vShRg, opCode(load_pd, &m[idxMy])));
#elif	defined(__AVX__)
					mMx = opCode(load_pd, &m[idxMy]);
					mMy = opCode(sub_pd, mel, opCode(permute2f128_pd, mMx, mMx, 0b00000001));
#else
					mMy = opCode(sub_pd, mel, opCode(load_pd, &m[idxMy]));
#endif
				}
				else
				{
					idxMy = ((idx - XC) << 1);

					mMy = opCode(sub_pd, mel, opCode(load_pd, &m[idxMy]));

					if (X[1] == YC-1)
					{
						idxPy = ((idx - Sf + XC) << 1);
#if	defined(__AVX512F__)
						mPy = opCode(sub_pd, opCode(permutexvar_pd, vShLf, opCode(load_pd, &m[idxPy])), mel);
#elif	defined(__AVX__)
						mMx = opCode(load_pd, &m[idxPy]);
						mPy = opCode(sub_pd, opCode(permute2f128_pd, mMx, mMx, 0b00000001), mel);
#else
						mPy = opCode(sub_pd, opCode(load_pd, &m[idxPy]), mel);
#endif
					}
					else
					{
						idxPy = ((idx + XC) << 1);
						mPy = opCode(sub_pd, opCode(load_pd, &m[idxPy]), mel);
					}
				}

				mPx = opCode(sub_pd, opCode(load_pd, &m[idxPx]), mel);
				mMx = opCode(sub_pd, mel, opCode(load_pd, &m[idxMx]));
				// mPy y mMy ya están cargado
				mPz = opCode(sub_pd, opCode(load_pd, &m[idxPz]), mel);
				mMz = opCode(sub_pd, mel, opCode(load_pd, &m[idxMz]));

				vel = opCode(load_pd, &v[idxV0]);//Carga v
				mod = opCode(mul_pd, mel, mel);

				mTp = opCode(md2_pd, mod);

				mod = opCode(mul_pd, mTp, ivZ2);	// Factor |mel|^2/z^2, util luego

				mCg = opCode(div_pd, mel, mTp);	// Ahora mCg tiene 1/mel

				// Meto en mSg = shuffled(mCg) (Intercambio parte real por parte imaginaria)
#if	defined(__AVX__)
				mSg = opCode(mul_pd, opCode(permute_pd, mCg, 0b01010101), cjg);
#else
				mSg = opCode(mul_pd, opCode(shuffle_pd, mCg, mCg, 0b00000001), cjg);
#endif

				// Calculo los gradientes
#if	defined(__AVX512F__)
				tGx = opCode(mul_pd, mPx, mCg);
				tGy = opCode(mul_pd, mPx, mSg);

				tGz = opCode(mask_add_pd,
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGy), _MM_PERM_BADC)),
					opCode(kmov, 0b0000000001010101),
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGx), _MM_PERM_BADC)),
					tGx);

				mdv = opCode(mask_add_pd, tGz, opCode(kmov, 0b0000000010101010), tGz, tGy);

				tGx = opCode(mul_pd, mMx, mCg);
				tGy = opCode(mul_pd, mMx, mSg);

				tGz = opCode(mask_add_pd,
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGy), _MM_PERM_BADC)),
					opCode(kmov, 0b0000000001010101),
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGx), _MM_PERM_BADC)),
					tGx);

				Grx = opCode(mask_add_pd, tGz, opCode(kmov, 0b0000000010101010), tGz, tGy);
				Grx = opCode(add_pd,
					opCode(mul_pd, mdv, mdv),
					opCode(mul_pd, Grx, Grx));

				tGx = opCode(mul_pd, mPy, mCg);
				tGy = opCode(mul_pd, mPy, mSg);

				tGz = opCode(mask_add_pd,
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGy), _MM_PERM_BADC)),
					opCode(kmov, 0b0000000001010101),
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGx), _MM_PERM_BADC)),
					tGx);

				mdv = opCode(mask_add_pd, tGz, opCode(kmov, 0b0000000010101010), tGz, tGy);

				tGx = opCode(mul_pd, mMy, mCg);
				tGy = opCode(mul_pd, mMy, mSg);

				tGz = opCode(mask_add_pd,
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGy), _MM_PERM_BADC)),
					opCode(kmov, 0b0000000001010101),
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGx), _MM_PERM_BADC)),
					tGx);

				Gry = opCode(mask_add_pd, tGz, opCode(kmov, 0b0000000010101010), tGz, tGy);
				Gry = opCode(add_pd,
					opCode(mul_pd, mdv, mdv),
					opCode(mul_pd, Gry, Gry));

				tGx = opCode(mul_pd, mPz, mCg);
				tGy = opCode(mul_pd, mPz, mSg);

				tGz = opCode(mask_add_pd,
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGy), _MM_PERM_BADC)),
					opCode(kmov, 0b0000000001010101),
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGx), _MM_PERM_BADC)),
					tGx);

				mdv = opCode(mask_add_pd, tGz, opCode(kmov, 0b0000000010101010), tGz, tGy);

				tGx = opCode(mul_pd, mMz, mCg);
				tGy = opCode(mul_pd, mMz, mSg);

				tGz = opCode(mask_add_pd,
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGy), _MM_PERM_BADC)),
					opCode(kmov, 0b0000000001010101),
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGx), _MM_PERM_BADC)),
					tGx);

				Grz = opCode(mask_add_pd, tGz, opCode(kmov, 0b0000000010101010), tGz, tGy);
				Grz = opCode(add_pd,
					opCode(mul_pd, mdv, mdv),
					opCode(mul_pd, Grz, Grz));

				tGx = opCode(mul_pd, vel, mCg);
				tGy = opCode(mul_pd, vel, mSg);

				tGz = opCode(mask_add_pd,
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGy), _MM_PERM_BADC)),
					opCode(kmov, 0b0000000001010101),
					opCode(castsi512_pd, opCode(shuffle_epi32, opCode(castpd_si512, tGx), _MM_PERM_BADC)),
					tGx);

				mdv = opCode(sub_pd, opCode(mask_add_pd, tGz, opCode(kmov, 0b0000000010101010), tGz, tGy), opCode(mul_pd,opCode(set1_pd,Rpct),ivZ));
#else				// Las instrucciones se llaman igual con AVX o con SSE3
				Grx = opCode(hadd_pd, opCode(mul_pd, mPx, mCg), opCode(mul_pd, mPx, mSg));
				mdv = opCode(hadd_pd, opCode(mul_pd, mMx, mCg), opCode(mul_pd, mMx, mSg));
				Grx = opCode(add_pd,
					opCode(mul_pd, mdv, mdv),
					opCode(mul_pd, Grx, Grx));

				Gry = opCode(hadd_pd, opCode(mul_pd, mPy, mCg), opCode(mul_pd, mPy, mSg));
				mdv = opCode(hadd_pd, opCode(mul_pd, mMy, mCg), opCode(mul_pd, mMy, mSg));
				Gry = opCode(add_pd,
					opCode(mul_pd, mdv, mdv),
					opCode(mul_pd, Gry, Gry));

				Grz = opCode(hadd_pd, opCode(mul_pd, mPz, mCg), opCode(mul_pd, mPz, mSg));
				mdv = opCode(hadd_pd, opCode(mul_pd, mMz, mCg), opCode(mul_pd, mMz, mSg));
				Grz = opCode(add_pd,
					opCode(mul_pd, mdv, mdv),
					opCode(mul_pd, Grz, Grz));

				mdv = opCode(sub_pd, opCode(hadd_pd, opCode(mul_pd, vel, mCg), opCode(mul_pd, vel, mSg)), opCode(mul_pd,opCode(set1_pd,Rpct),ivZ));
#endif
				tGx = opCode(mul_pd, mod, Grx);
				tGy = opCode(mul_pd, mod, Gry);
				tGz = opCode(mul_pd, mod, Grz);

				tKp = opCode(mul_pd, mod, opCode(mul_pd, mdv, mdv));

				Grx = opCode(sub_pd, mel, shVc);
				Gry = opCode(mul_pd, Grx, Grx);
				Grz = opCode(md2_pd, Gry);
				Gry = opCode(mul_pd, Grz, ivZ2);
				Frho = opCode(sqrt_pd, Gry);


				/* Saxion and Axion potential energies without norm-factor
					mSg = Saxion potential (|phi|^2)-1
					mCg = (1-cos theta)
				*/
				switch	(VQcd & V_PQ) {
					case V_PQ1:
						mSg = opCode(sub_pd, Gry, one);
						mod = opCode(mul_pd, mSg, mSg);   // (|rho|^2-1)^2
					break;
					case V_PQ3:
						mSg = opCode(sub_pd, Gry, one);
						mod = opCode(mul_pd, mSg, mSg);   // (|rho|^2-1)^2
						mSg = opCode(sub_pd, opCode(sqrt_pd,Gry), one); // partial (|rho|-1)
						mSg = opCode(mul_pd, opCode(set1_pd,4.0), opCode(mul_pd, mSg, mSg)); // 4(rho-1)^2
						mod = opCode(kkk_pd,mSg,mod,Gry,one);
					break;
					case V_PQ2:
						mSg = opCode(sub_pd, opCode(mul_pd, Gry, Gry), one);
						mod = opCode(mul_pd, mSg, mSg);   // (|rho|^4-1)^2
					break;
				}

				switch	(VQcd & V_QCD) {
					case V_QCD1:
						/* We should use 1-Re(Phi)/R but behaves very bad */
						// mCg = opCode(sub_pd, one, opCode(div_pd, Grx, opCode(sqrt_pd, Grz)));  // 1-m/|m|
						/* We use VQCDC instead */
						mCg = opCode(sub_pd, one, opCode(div_pd, Grx, opCode(sqrt_pd, Grz)));  // 1-m/|m|
					break;
					case V_QCDV:
						/* (1-Re'/Z), -Im/Z */
						mTp = opCode(sub_pd, qcd2, opCode(mul_pd, Grx, iiiZ));
						/* 0.5*((1-Re'/Z)^2+(Im/Z)^2) */
						mCg = opCode(mul_pd, hVec, opCode(md2_pd, opCode(mul_pd,mTp,mTp) ));
					break;
					case V_QCD2:
						/* (1 - Im(Phi)^2/|Phi|^2)/2 = */
						mCg = opCode(mul_pd, hVec, opCode(sub_pd, one, opCode(div_pd, Gry, Grz)));
					break;
					case V_QCDC:
						/* (1 - Re(|phi)/|Phi|) */
						mCg = opCode(sub_pd, one, opCode(div_pd, Grx, opCode(sqrt_pd, Grz)));  // 1-m/|m|
					break;
					default:
					case V_QCDL:
						/*TODO*/
					case V_QCD0:
						// mCg = one; // whatever mCg is will be multiplied by zero;
					break;
				}


#if	defined(__AVX512F__)
				tVp = opCode(mask_blend_pd, opCode(kmov, 0b10101010), mod, opCode(permute_pd, mCg, 0b01010101));
#elif	defined(__AVX__)
				tVp = opCode(blend_pd, mod, opCode(permute_pd, mCg, 0b00000101), 0b00001010);
#else
				tVp = opCode(shuffle_pd, mod, mCg, 0b00000001);
#endif
				if	(emask & EN_MAP) {
					mdv = opCode(add_pd,
						opCode(add_pd,
							opCode(mul_pd, tKp, opCode(mul_pd,hVec,ivZ2)), /* non-conformal kinetic energy */
							opCode(mul_pd, opCode(add_pd, tGx, opCode(add_pd, tGy, tGz)), oVec)),
						opCode(mul_pd, pVec, tVp));

						//masked map
						if (emask == EN_MAPMASK)
							mdv = opCode(mul_pd,Mask,mdv);

						opCode(store_pd, tmpS, mdv);

					#pragma unroll
					for (int ih=0; ih<step; ih++)
					{
						unsigned long long iNx   = (X[0]/step + (X[1]+ih*YC)*Lx + X[2]*Sf);
						m2[iNx]    = tmpS[(ih<<1)+1]; // Theta field
						m2[iNx+Vt] = tmpS[(ih<<1)];   // Rho field
					}
				}

//-----------------------------------------------------------------------------
// TOTAL ENERGY
//-----------------------------------------------------------------------------

if (emask & EN_ENE){
#if	defined(__AVX512F__)
				opCode(store_pd, tmpS, tGx);
				Gxrho += tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
				Gxth  += tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7];

				opCode(store_pd, tmpS, tGy);
				Gyrho += tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
				Gyth  += tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7];

				opCode(store_pd, tmpS, tGz);
				Gzrho += tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
				Gzth  += tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7];

				opCode(store_pd, tmpS, tVp);
				Vrho += tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
				Vth  += tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7];

				opCode(store_pd, tmpS, tKp);
				Krho += tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
				Kth  += tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7];

				opCode(store_pd, tmpS, Frho);
				Rrho += tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];

#elif defined(__AVX__)
				opCode(store_pd, tmpS, tGx);
				Gxrho += tmpS[0] + tmpS[2];
				Gxth  += tmpS[1] + tmpS[3];

				opCode(store_pd, tmpS, tGy);
				Gyrho += tmpS[0] + tmpS[2];
				Gyth  += tmpS[1] + tmpS[3];

				opCode(store_pd, tmpS, tGz);
				Gzrho += tmpS[0] + tmpS[2];
				Gzth  += tmpS[1] + tmpS[3];

				opCode(store_pd, tmpS, tVp);
				Vrho += tmpS[0] + tmpS[2];
				Vth  += tmpS[1] + tmpS[3];

				opCode(store_pd, tmpS, tKp);
				Krho += tmpS[0] + tmpS[2];
				Kth  += tmpS[1] + tmpS[3];

				opCode(store_pd, tmpS, Frho);
				Rrho += tmpS[0] + tmpS[2];
#else
				opCode(store_pd, tmpS, tGx);
				Gxrho += tmpS[0];
				Gxth  += tmpS[1];

				opCode(store_pd, tmpS, tGy);
				Gyrho += tmpS[0];
				Gyth  += tmpS[1];

				opCode(store_pd, tmpS, tGz);
				Gzrho += tmpS[0];
				Gzth  += tmpS[1];

				opCode(store_pd, tmpS, tVp);
				Vrho += tmpS[0];
				Vth  += tmpS[1];

				opCode(store_pd, tmpS, tKp);
				Krho += tmpS[0];
				Kth  += tmpS[1];

				opCode(store_pd, tmpS, Frho);
				Rrho += tmpS[0];
#endif
}

//-----------------------------------------------------------------------------
// MASKED ENERGY
//-----------------------------------------------------------------------------

// if requested and required by having some element inside the mask!
				if ((emask & EN_MASK) && (ups > 0) )
				{
#if	defined(__AVX512F__)
								opCode(store_pd, tmpS, opCode(mul_pd,tGx,Mask));
								GxrhoM +=  tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
								GxthM  +=  tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7];

								opCode(store_pd, tmpS, opCode(mul_pd,tGy,Mask));
								GyrhoM +=  tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
								GythM  +=  tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7];

								opCode(store_pd, tmpS, opCode(mul_pd,tGz,Mask));
								GzrhoM +=  tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
								GzthM  +=  tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7];

								opCode(store_pd, tmpS, opCode(mul_pd,tVp,Mask));
								VrhoM  +=  tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
								VthM   +=  tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7];

								opCode(store_pd, tmpS, opCode(mul_pd,tKp,Mask));
								KrhoM  +=  tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
								KthM   +=  tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7];

								opCode(store_pd, tmpS, opCode(mul_pd,Frho,Mask));
								RrhoM  +=  tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
#elif defined(__AVX__)
								opCode(store_pd, tmpS, opCode(mul_pd,tGx,Mask));
								GxrhoM += tmpS[0] + tmpS[2];
								GxthM  += tmpS[1] + tmpS[3];

								opCode(store_pd, tmpS, opCode(mul_pd,tGy,Mask));
								GyrhoM += tmpS[0] + tmpS[2];
								GythM  += tmpS[1] + tmpS[3];

								opCode(store_pd, tmpS, opCode(mul_pd,tGz,Mask));
								GzrhoM += tmpS[0] + tmpS[2];
								GzthM  += tmpS[1] + tmpS[3];

								opCode(store_pd, tmpS, opCode(mul_pd,tVp,Mask));
								VrhoM  += tmpS[0] + tmpS[2];
								VthM   += tmpS[1] + tmpS[3];

								opCode(store_pd, tmpS, opCode(mul_pd,tKp,Mask));
								KrhoM  += tmpS[0] + tmpS[2];
								KthM   += tmpS[1] + tmpS[3];

								opCode(store_pd, tmpS, opCode(mul_pd,Frho,Mask));
								RrhoM  +=  tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6];
#else
								opCode(store_pd, tmpS, opCode(mul_pd,tGx,Mask));
								GxrhoM +=  tmpS[0];
								GxthM  +=  tmpS[1];

								opCode(store_pd, tmpS, opCode(mul_pd,tGy,Mask));
								GyrhoM +=  tmpS[0];
								GythM  +=  tmpS[1];

								opCode(store_pd, tmpS, opCode(mul_pd,tGz,Mask));
								GzrhoM +=  tmpS[0];
								GzthM  +=  tmpS[1];

								opCode(store_pd, tmpS, opCode(mul_pd,tVp,Mask));
								VrhoM  +=  tmpS[0] ;
								VthM   +=  tmpS[1] ;

								opCode(store_pd, tmpS, opCode(mul_pd,tKp,Mask));
								KrhoM  +=  tmpS[0] ;
								KthM   +=  tmpS[1] ;

								opCode(store_pd, tmpS, opCode(mul_pd,Frho,Mask));
								RrhoM  +=  tmpS[0];
#endif
				} //end masked energy
			} //end for loop
		} //end parallel

		eRes[RH_GRX] = Gxrho*o2;
		eRes[TH_GRX] = Gxth *o2;
		eRes[RH_GRY] = Gyrho*o2;
		eRes[TH_GRY] = Gyth *o2;
		eRes[RH_GRZ] = Gzrho*o2;
		eRes[TH_GRZ] = Gzth *o2;
		eRes[RH_POT] = Vrho *lZ;
		eRes[TH_POT] = Vth  *zQ;
		eRes[RH_KIN] = Krho *.5*iR2;
		eRes[TH_KIN] = Kth  *.5*iR2;

		eRes[RH_GRXM] = GxrhoM*o2;
		eRes[TH_GRXM] = GxthM *o2;
		eRes[RH_GRYM] = GyrhoM*o2;
		eRes[TH_GRYM] = GythM *o2;
		eRes[RH_GRZM] = GzrhoM*o2;
		eRes[TH_GRZM] = GzthM *o2;
		eRes[RH_POTM] = VrhoM *lZ;
		eRes[TH_POTM] = VthM  *zQ;
		eRes[RH_KINM] = KrhoM *.5*iR2;
		eRes[TH_KINM] = KthM  *.5*iR2;
		eRes[RH_RHOM] = RrhoM;

		eRes[MM_NUMM] = nummask;

#undef	_MData_
#undef	step
} //end loop DOUBLE precision
	else if (precision == FIELD_SINGLE)
	{
#if	defined(__AVX512F__)
	#define	_MData_ __m512
	#define	step 8
#elif	defined(__AVX__)
	#define	_MData_ __m256
	#define	step 4
#else
	#define	_MData_ __m128
	#define	step 2
#endif
		double	Vrho  = 0., Vth  = 0., Krho  = 0., Kth  = 0., Gxrho  = 0., Gxth  = 0., Gyrho  = 0., Gyth  = 0., Gzrho  = 0., Gzth  = 0.;
		double	VrhoM = 0., VthM = 0., KrhoM = 0., KthM = 0., GxrhoM = 0., GxthM = 0., GyrhoM = 0., GythM = 0., GzrhoM = 0., GzthM = 0.;
		double	Rrho  = 0., RrhoM=0., nummask = 0.;

		const float * __restrict__ m	= (const float * __restrict__) __builtin_assume_aligned (m_,  Align);
		const float * __restrict__ v	= (const float * __restrict__) __builtin_assume_aligned (v_,  Align);
		      float * __restrict__ m2	= (      float * __restrict__) __builtin_assume_aligned (m2_, Align);

		double * __restrict__ eRes	= (double * __restrict__) eRes_;

		const float zR  = R;
		const float iz  = (float) (1.f/zR);
		const float iz2 = iz*iz;
		//const float zQ = 9.f*powf(zR, nQcd+2.);
		const float zQ = aMass2*zR*zR;
		const float lZ = 0.25f*LL*zR*zR;
		const float sh = shift;				// Makes clang happy
		const float Rpctf = (float) Rpct;				// for Saxion kinetic opCode(mul_ps,opCos(set1_ps,Rpctf),ivZ)

#if	defined(__AVX512F__)
		const size_t XC = (Lx<<3);
		const size_t YC = (Lx>>3);
// Usa constexpr y setr_epi64
		const float __attribute__((aligned(Align))) cjgAux[16]  = { 1.,-1., 1.,-1., 1.,-1., 1.,-1., 1.,-1., 1.,-1., 1.,-1., 1.,-1. };
		const float __attribute__((aligned(Align))) QCD2Aux[16] = { 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0. };
		const float __attribute__((aligned(Align))) ivZAux[16]  = { iz, 0., iz, 0., iz, 0., iz, 0., iz, 0., iz, 0., iz, 0., iz, 0. };
		const float __attribute__((aligned(Align))) shfAux[16]  = { sh, 0., sh, 0., sh, 0., sh, 0., sh, 0., sh, 0., sh, 0., sh, 0. };
		const float __attribute__((aligned(Align))) lzQAux[16]  = { lZ, zQ, lZ, zQ, lZ, zQ, lZ, zQ, lZ, zQ, lZ, zQ, lZ, zQ, lZ, zQ };
		const int   __attribute__((aligned(Align))) shfRg[16]   = {14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
		const int   __attribute__((aligned(Align))) shfLf[16]   = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1};

		const auto vShRg = opCode(load_si512, shfRg);
		const auto vShLf = opCode(load_si512, shfLf);
#elif	defined(__AVX__)
		const size_t XC = (Lx<<2);
		const size_t YC = (Lx>>2);

		const float __attribute__((aligned(Align))) cjgAux[8]  = { 1.,-1., 1.,-1., 1.,-1., 1.,-1. };
		const float __attribute__((aligned(Align))) QCD2Aux[8] = { 1., 0., 1., 0., 1., 0., 1., 0. };
		const float __attribute__((aligned(Align))) ivZAux[8]  = { iz, 0., iz, 0., iz, 0., iz, 0. };	// Only real part
		const float __attribute__((aligned(Align))) shfAux[8]  = { sh, 0., sh, 0., sh, 0., sh, 0.};
		const float __attribute__((aligned(Align))) lzQAux[8]  = { lZ, zQ, lZ, zQ, lZ, zQ, lZ, zQ };
#else
		const size_t XC = (Lx<<1);
		const size_t YC = (Lx>>1);

		const float __attribute__((aligned(Align))) cjgAux[4]  = { 1.,-1., 1.,-1. };
		const float __attribute__((aligned(Align))) QCD2Aux[4] = { 1., 0., 1., 0. };
		const float __attribute__((aligned(Align))) ivZAux[4]  = { iz, 0., iz, 0. };	// Only real part
		const float __attribute__((aligned(Align))) shfAux[4]  = { sh, 0., sh, 0. };
		const float __attribute__((aligned(Align))) lzQAux[4]  = { lZ, zQ, lZ, zQ };
#endif

		const _MData_ cjg  = opCode(load_ps, cjgAux);
		const _MData_ ivZ  = opCode(load_ps, ivZAux);
		const _MData_ shVc = opCode(load_ps, shfAux);
		const _MData_ pVec = opCode(load_ps, lzQAux);
		const _MData_ one  = opCode(set1_ps, 1.f);
		const _MData_ hVec = opCode(set1_ps, 0.5f);
		const _MData_ ivZ2 = opCode(set1_ps, iz2);
		const _MData_ oVec = opCode(set1_ps, o2);
		//for VQCD2
		const _MData_ qcd2 = opCode(load_ps, QCD2Aux);
		const _MData_ iiiZ = opCode(set1_ps, iz);

		#pragma omp parallel default(shared)
		{
			_MData_ mel, vel, mPx, mMx, mPy, mMy, mPz, mMz, mdv, mod, mTp;
			_MData_ Grx, Gry, Grz, tGx, tGy, tGz, tVp, tKp, mCg, mSg;
			_MData_ Mask, Frho;

			float tmpS[2*step] __attribute__((aligned(Align)));

			#pragma omp for schedule(static) reduction(+:Vrho,Vth,Krho,Kth,Gxrho,Gxth,Gyrho,Gyth,Gzrho,Gzth,VrhoM,VthM,KrhoM,KthM,GxrhoM,GxthM,GyrhoM,GythM,GzrhoM,GzthM,Rrho,RrhoM,nummask)
			for (size_t idx = Vo; idx < Vf; idx += step)
			{

				size_t X[3], idxMx, idxPx, idxMy, idxPy, idxMz, idxPz, idxP0, idxV0;

				idxPz = ((idx+Sf) << 1);
				idxMz = ((idx-Sf) << 1);
				idxP0 =  (idx     << 1);
				idxV0 = (idx - NN*Sf) << 1;
// conformal field value
				mel = opCode(load_ps, &m[idxP0]);

				{
					size_t tmi = idx/XC;

					X[2] = tmi/YC;
					X[1] = tmi - X[2]*YC;
					X[0] = idx - tmi*XC;
					X[2] -= NN; // Removes ghost zone
				}


// Prepare mask in m2 (only if m2 contains the mask in complex notation)
// counter to check if some of the entries of the vector is in the mask
				size_t ups = 0;

				if (emask & EN_MASK){
					for (int ih=0; ih<step; ih++){
						unsigned long long iNx   = (X[0]/step + (X[1]+ih*YC)*Lx + X[2]*Sf);
						if (strdaa[iNx] & STRING_MASK)
						{
							ups += 1;}
					}
					// If required prepare mask
					if (ups > 0)
					{
						#pragma unroll
							for (int ih=0; ih<step; ih++){
							unsigned long long iNx   = (X[0]/step + (X[1]+ih*YC)*Lx + X[2]*Sf);
							if (strdaa[iNx] & STRING_MASK){
								tmpS[(ih<<1)+1] = 1.f; // imag part
								tmpS[(ih<<1)]   = 1.f; // real part
							} else {
								tmpS[(ih<<1)+1] = 0.f; // imag part
								tmpS[(ih<<1)]   = 0.f; // real part
							}
						}
						Mask = opCode(load_ps, tmpS);
						nummask += (double) ups;
					}
					// If only masked energy required there is nothing else to do
					if ( (ups == 0) && (emask == EN_MASK) )
						continue;
					// If map of masked energy ; setm2 to 0 and leave;
					if ( (ups == 0) && (emask == EN_MAPMASK) ) {
						#pragma unroll
						for (int ih=0; ih<step; ih++) {
							unsigned long long iNx   = (X[0]/step + (X[1]+ih*YC)*Lx + X[2]*Sf);
							m2[iNx]    = 0;  m2[iNx+Vt] = 0;   // theta and Rho field
						}
						continue;
					}
				}

// calculate idx of neighbours and gradients
				if (X[0] == XC-step)
					idxPx = ((idx - XC + step) << 1);
				else
					idxPx = ((idx + step) << 1);

				if (X[0] == 0)
					idxMx = ((idx + XC - step) << 1);
				else
					idxMx = ((idx - step) << 1);

				if (X[1] == 0)
				{
					idxMy = ((idx + Sf - XC) << 1);
					idxPy = ((idx + XC) << 1);

					mPy = opCode(sub_ps, opCode(load_ps, &m[idxPy]), mel);
#if	defined(__AVX512F__)
					mMy = opCode(sub_ps, mel, opCode(permutexvar_ps, vShRg, opCode(load_ps, &m[idxMy])));
#elif	defined(__AVX2__)
					mMy = opCode(sub_ps, mel, opCode(permutevar8x32_ps, opCode(load_ps, &m[idxMy]), opCode(setr_epi32, 6,7,0,1,2,3,4,5)));
#elif	defined(__AVX__)
					mMx = opCode(permute_ps, opCode(load_ps, &m[idxMy]), 0b01001110);
					mMz = opCode(permute2f128_ps, mMx, mMx, 0b00000001);
					mMy = opCode(sub_ps, mel, opCode(blend_ps, mMx, mMz, 0b00110011));
#else
					mMx = opCode(load_ps, &m[idxMy]);
					mMy = opCode(sub_ps, mel, opCode(shuffle_ps, mMx, mMx, 0b01001110));
#endif
				}
				else
				{
					idxMy = ((idx - XC) << 1);

					mMy = opCode(sub_ps, mel, opCode(load_ps, &m[idxMy]));

					if (X[1] == YC-1)
					{
						idxPy = ((idx - Sf + XC) << 1);
#if	defined(__AVX512F__)
						mPy = opCode(sub_ps, opCode(permutexvar_ps, vShLf, opCode(load_ps, &m[idxPy])), mel);
#elif	defined(__AVX2__)
						mPy = opCode(sub_ps, opCode(permutevar8x32_ps, opCode(load_ps, &m[idxPy]), opCode(setr_epi32, 2,3,4,5,6,7,0,1)), mel);
#elif	defined(__AVX__)
						mMx = opCode(permute_ps, opCode(load_ps, &m[idxPy]), 0b01001110);
						mMz = opCode(permute2f128_ps, mMx, mMx, 0b00000001);
						mPy = opCode(sub_ps, opCode(blend_ps, mMx, mMz, 0b11001100), mel);
#else
						mMx = opCode(load_ps, &m[idxPy]);
						mPy = opCode(sub_ps, opCode(shuffle_ps, mMx, mMx, 0b01001110), mel);
#endif
					}
					else
					{
						idxPy = ((idx + XC) << 1);
						mPy = opCode(sub_ps, opCode(load_ps, &m[idxPy]), mel);
					}
				}

// Start gradient e computation
				mPx = opCode(sub_ps, opCode(load_ps, &m[idxPx]), mel);
				mMx = opCode(sub_ps, mel, opCode(load_ps, &m[idxMx]));
// mPy, mMy already loaded
				mPz = opCode(sub_ps, opCode(load_ps, &m[idxPz]), mel);
				mMz = opCode(sub_ps, mel, opCode(load_ps, &m[idxMz]));
// load field velocity
				vel = opCode(load_ps, &v[idxV0]);
// r^2, i^2...
				mod = opCode(mul_ps, mel, mel);
// r^2+i^2, r^2+i^2  (m^2)
				mTp = opCode(md2_ps, mod);
// Factor |mel|^2/z^2, util luego
				mod = opCode(mul_ps, mTp, ivZ2);
// r/m^2, i/m^2
				mCg = opCode(div_ps, mel, mTp);	// Ahora mCg tiene 1/mel

// Meto en mSg = shuffled(mCg) (Intercambio parte real por parte imaginaria)
// i/m^2, r/m^2
#if	defined(__AVX__)
				mSg = opCode(mul_ps, cjg, opCode(permute_ps, mCg, 0b10110001));
#else
				mSg = opCode(mul_ps, cjg, opCode(shuffle_ps, mCg, mCg, 0b10110001));
#endif

// Gradients
#if	defined(__AVX512F__)
				tGx = opCode(mul_ps, mPx, mCg);
				tGy = opCode(mul_ps, mPx, mSg);

				tGz = opCode(mask_add_ps,
					opCode(permute_ps, tGy, 0b10110001),
					opCode(kmov, 0b0101010101010101),
					opCode(permute_ps, tGx, 0b10110001),
					tGx);

				mdv = opCode(mask_add_ps, tGz, opCode(kmov, 0b1010101010101010), tGz, tGy);

				tGx = opCode(mul_ps, mMx, mCg);
				tGy = opCode(mul_ps, mMx, mSg);

				tGz = opCode(mask_add_ps,
					opCode(permute_ps, tGy, 0b10110001),
					opCode(kmov, 0b0101010101010101),
					opCode(permute_ps, tGx, 0b10110001),
					tGx);

				Grx = opCode(mask_add_ps, tGz, opCode(kmov, 0b1010101010101010), tGz, tGy);
				Grx = opCode(add_ps,
					opCode(mul_ps, mdv, mdv),
					opCode(mul_ps, Grx, Grx));

				tGx = opCode(mul_ps, mPy, mCg);
				tGy = opCode(mul_ps, mPy, mSg);

				tGz = opCode(mask_add_ps,
					opCode(permute_ps, tGy, 0b10110001),
					opCode(kmov, 0b0101010101010101),
					opCode(permute_ps, tGx, 0b10110001),
					tGx);

				mdv = opCode(mask_add_ps, tGz, opCode(kmov, 0b1010101010101010), tGz, tGy);

				tGx = opCode(mul_ps, mMy, mCg);
				tGy = opCode(mul_ps, mMy, mSg);

				tGz = opCode(mask_add_ps,
					opCode(permute_ps, tGy, 0b10110001),
					opCode(kmov, 0b0101010101010101),
					opCode(permute_ps, tGx, 0b10110001),
					tGx);

				Gry = opCode(mask_add_ps, tGz, opCode(kmov, 0b1010101010101010), tGz, tGy);
				Gry = opCode(add_ps,
					opCode(mul_ps, mdv, mdv),
					opCode(mul_ps, Gry, Gry));

				tGx = opCode(mul_ps, mPz, mCg);
				tGy = opCode(mul_ps, mPz, mSg);

				tGz = opCode(mask_add_ps,
					opCode(permute_ps, tGy, 0b10110001),
					opCode(kmov, 0b0101010101010101),
					opCode(permute_ps, tGx, 0b10110001),
					tGx);

				mdv = opCode(mask_add_ps, tGz, opCode(kmov, 0b1010101010101010), tGz, tGy);

				tGx = opCode(mul_ps, mMz, mCg);
				tGy = opCode(mul_ps, mMz, mSg);

				tGz = opCode(mask_add_ps,
					opCode(permute_ps, tGy, 0b10110001),
					opCode(kmov, 0b0101010101010101),
					opCode(permute_ps, tGx, 0b10110001),
					tGx);

				Grz = opCode(mask_add_ps, tGz, opCode(kmov, 0b1010101010101010), tGz, tGy);
				Grz = opCode(add_ps,
					opCode(mul_ps, mdv, mdv),
					opCode(mul_ps, Grz, Grz));

				tGx = opCode(mul_ps, vel, mCg);
				tGy = opCode(mul_ps, vel, mSg);

				tGz = opCode(mask_add_ps,
					opCode(permute_ps, tGy, 0b10110001),
					opCode(kmov, 0b0101010101010101),
					opCode(permute_ps, tGx, 0b10110001),
					tGx);

				mdv = opCode(sub_ps, opCode(mask_add_ps, tGz, opCode(kmov, 0b1010101010101010), tGz, tGy), opCode(mul_ps,opCode(set1_ps,Rpctf),ivZ));
#elif	defined(__AVX__)
				Grx = opCode(permute_ps, opCode(hadd_ps, opCode(mul_ps, mPx, mCg), opCode(mul_ps, mPx, mSg)), 0b11011000);
				mdv = opCode(permute_ps, opCode(hadd_ps, opCode(mul_ps, mMx, mCg), opCode(mul_ps, mMx, mSg)), 0b11011000);
				Grx = opCode(add_ps,
					opCode(mul_ps, mdv, mdv),
					opCode(mul_ps, Grx, Grx));

				Gry = opCode(permute_ps, opCode(hadd_ps, opCode(mul_ps, mPy, mCg), opCode(mul_ps, mPy, mSg)), 0b11011000);
				mdv = opCode(permute_ps, opCode(hadd_ps, opCode(mul_ps, mMy, mCg), opCode(mul_ps, mMy, mSg)), 0b11011000);
				Gry = opCode(add_ps,
					opCode(mul_ps, mdv, mdv),
					opCode(mul_ps, Gry, Gry));

				Grz = opCode(permute_ps, opCode(hadd_ps, opCode(mul_ps, mPz, mCg), opCode(mul_ps, mPz, mSg)), 0b11011000);
				mdv = opCode(permute_ps, opCode(hadd_ps, opCode(mul_ps, mMz, mCg), opCode(mul_ps, mMz, mSg)), 0b11011000);
				Grz = opCode(add_ps,
					opCode(mul_ps, mdv, mdv),
					opCode(mul_ps, Grz, Grz));

				mdv = opCode(sub_ps, opCode(permute_ps, opCode(hadd_ps, opCode(mul_ps, vel, mCg), opCode(mul_ps, vel, mSg)), 0b11011000), opCode(mul_ps,opCode(set1_ps,Rpctf),ivZ));
#else
				tKp = opCode(hadd_ps, opCode(mul_ps, vel, mCg), opCode(mul_ps, vel, mSg));

				tGx = opCode(hadd_ps, opCode(mul_ps, mPx, mCg), opCode(mul_ps, mPx, mSg));
				mdv = opCode(hadd_ps, opCode(mul_ps, mMx, mCg), opCode(mul_ps, mMx, mSg));
				tVp = opCode(shuffle_ps, tGx, tGx, 0b11011000);
				vel = opCode(shuffle_ps, mdv, mdv, 0b11011000);
				Grx = opCode(add_ps,
					opCode(mul_ps, vel, vel),
					opCode(mul_ps, tVp, tVp));

				tGy = opCode(hadd_ps, opCode(mul_ps, mPy, mCg), opCode(mul_ps, mPy, mSg));
				mdv = opCode(hadd_ps, opCode(mul_ps, mMy, mCg), opCode(mul_ps, mMy, mSg));
				tVp = opCode(shuffle_ps, tGy, tGy, 0b11011000);
				vel = opCode(shuffle_ps, mdv, mdv, 0b11011000);
				Gry = opCode(add_ps,
					opCode(mul_ps, vel, vel),
					opCode(mul_ps, tVp, tVp));

				tGz = opCode(hadd_ps, opCode(mul_ps, mPz, mCg), opCode(mul_ps, mPz, mSg));
				mdv = opCode(hadd_ps, opCode(mul_ps, mMz, mCg), opCode(mul_ps, mMz, mSg));
				tVp = opCode(shuffle_ps, tGz, tGz, 0b11011000);
				vel = opCode(shuffle_ps, mdv, mdv, 0b11011000);
				Grz = opCode(add_ps,
					opCode(mul_ps, vel, vel),
					opCode(mul_ps, tVp, tVp));

				mdv = opCode(sub_ps, opCode(shuffle_ps, tKp, tKp, 0b11011000), opCode(mul_ps,opCode(set1_ps,Rpctf),ivZ));
#endif

// Theta gradient energy times mod^2/z^2
				tGx = opCode(mul_ps, mod, Grx);
				tGy = opCode(mul_ps, mod, Gry);
				tGz = opCode(mul_ps, mod, Grz);
// Theta kinetic energy times mod^2/z^2
				tKp = opCode(mul_ps, opCode(mul_ps, mdv, mdv), mod);

// RE-S=Re', Im, ...
				Grx = opCode(sub_ps, mel, shVc);
// (Re-s)^2,Im^2
				Gry = opCode(mul_ps, Grx, Grx);
// (Re-s)^2+Im^2,(Re-s)^2+Im^2
				Grz = opCode(md2_ps, Gry);
// (Re-s)^2+Im^2/z2,(Re-s)^2+Im^2/z2
				Gry = opCode(mul_ps, Grz, ivZ2);
// Rho, Rho (duplicated)
				Frho = opCode(sqrt_ps, Gry);

				/* Saxion and Axion potential energies without norm-factor
					mod = Saxion potential (|phi|^2-1)^2
					mCg = (1-cos theta)
				*/
				switch	(VQcd & V_PQ) {
					case V_PQ1:
						mSg = opCode(sub_ps, Gry, one); // |rho|^2-1
						mod = opCode(mul_ps, mSg, mSg);   // (|rho|^2-1)^2
					break;
					case V_PQ3:
						mSg = opCode(sub_ps, Gry, one);
						mod = opCode(mul_ps, mSg, mSg);   // (|rho|^2-1)^2
						mSg = opCode(sub_ps, opCode(sqrt_ps,Gry), one); // partial (|rho|-1)
						mSg = opCode(mul_ps, opCode(set1_ps,4.0), opCode(mul_ps, mSg, mSg)); // 4(rho-1)^2
						mod = opCode(kkk_ps,mSg,mod,Gry,one);
					break;
					case V_PQ2:
						mSg = opCode(sub_ps, opCode(mul_ps, Gry, Gry), one); // |rho|^2-1
						mod = opCode(mul_ps, mSg, mSg);   // (|rho|^4-1)^2
					break;
				}

				switch	(VQcd & V_QCD) {
					case V_QCD1:
					/* We should use 1-Re(Phi)/R but behaves very bad */
					// mCg = opCode(sub_pd, one, opCode(div_pd, Grx, opCode(sqrt_pd, Grz)));  // 1-m/|m|
					/* We use VQCDC instead */
					mCg = opCode(sub_ps, one, opCode(div_ps, Grx, opCode(sqrt_ps, Grz)));  // 1-m/|m|
					break;
					case V_QCDV:
						/* (1-Re'/Z), -Im/Z */
						mTp = opCode(sub_ps, qcd2, opCode(mul_ps, Grx, iiiZ));
						/* 0.5*((1-Re'/Z)^2+(Im/Z)^2) */
						mCg = opCode(mul_ps, hVec, opCode(md2_ps, opCode(mul_ps,mTp,mTp) ));
					break;
					case V_QCD2:
						/* (1 - Im(Phi)^2/|Phi|^2)/2 = */
						mCg = opCode(mul_ps, hVec, opCode(sub_ps, one, opCode(div_ps, Gry, Grz)));
					break;
					case V_QCDC:
						/* (1 - Re(|phi)/|Phi|) */
						mCg = opCode(sub_ps, one, opCode(div_ps, Grx, opCode(sqrt_ps, Grz)));  // 1-m/|m|
					break;
					default:
					case V_QCDL:
						/*TODO*/
					case V_QCD0:
						// mCg = one; // whatever mCg is will be multiplied by zero;
					break;
				}

				// now combine axion and saxion V in one vector
				// mod = Sgood_1 shit Sgood_2 shit
				// mCg = Agood_1 shit Agood_2 shit
				// tVp = Sgood_1
#if	defined(__AVX512F__)
				tVp = opCode(mask_blend_ps, opCode(kmov, 0b1010101010101010), mod, opCode(permute_ps, mCg, 0b10110001));
#elif	defined(__AVX__)
				// permute > 1-Im/M , 1-Re'/M
				// blend   > (|rho|^2-1)^2, 1-Re'/M, ...
				tVp = opCode(blend_ps, mod, opCode(permute_ps, mCg, 0b10110001), 0b10101010);
#else
				mdv = opCode(shuffle_ps, mod, mCg, 0b10001000); //Era 11011000  //  1-Im/M , 1-Re'/M
				tVp = opCode(shuffle_ps, mdv, mdv, 0b11011000); 								//  (|rho|^2-1)^2, 1-Re'/M, ...
#endif

// Copy energy map to m2
				if (emask & EN_MAP) {
// Total energy
					mdv = opCode(add_ps,
						opCode(add_ps,
							opCode(mul_ps, tKp, opCode(mul_ps, hVec, ivZ2)), /* non-conformal kinetic energy */
							opCode(mul_ps, opCode(add_ps, tGx, opCode(add_ps, tGy, tGz)), oVec)),
						opCode(mul_ps, tVp, pVec));

					//masked map?
					if (emask == EN_MAPMASK)
						mdv = opCode(mul_ps,Mask,mdv);

					opCode(store_ps, tmpS, mdv);

					#pragma unroll
					for (int ih=0; ih<step; ih++)
					{
						unsigned long long iNx   = (X[0]/step + (X[1]+ih*YC)*Lx + X[2]*Sf);
						m2[iNx]    = tmpS[(ih<<1)+1]; // Theta field
						m2[iNx+Vt] = tmpS[(ih<<1)];   // Rho field
					}
				}

//-----------------------------------------------------------------------------
// TOTAL ENERGY
//-----------------------------------------------------------------------------

			if (emask & EN_ENE){
#if	defined(__AVX512F__)
				opCode(store_ps, tmpS, tGx);
				Gxrho += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
				Gxth  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7] + tmpS[9] + tmpS[11] + tmpS[13] + tmpS[15]);

				opCode(store_ps, tmpS, tGy);
				Gyrho += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
				Gyth  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7] + tmpS[9] + tmpS[11] + tmpS[13] + tmpS[15]);

				opCode(store_ps, tmpS, tGz);
				Gzrho += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
				Gzth  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7] + tmpS[9] + tmpS[11] + tmpS[13] + tmpS[15]);

				opCode(store_ps, tmpS, tVp);
				Vrho  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
				Vth   += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7] + tmpS[9] + tmpS[11] + tmpS[13] + tmpS[15]);

				opCode(store_ps, tmpS, tKp);
				Krho  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
				Kth   += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7] + tmpS[9] + tmpS[11] + tmpS[13] + tmpS[15]);

				opCode(store_ps, tmpS, Frho);
				Rrho  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
#elif defined(__AVX__)
				opCode(store_ps, tmpS, tGx);
				Gxrho += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
				Gxth  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7]);

				opCode(store_ps, tmpS, tGy);
				Gyrho += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
				Gyth  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7]);

				opCode(store_ps, tmpS, tGz);
				Gzrho += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
				Gzth  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7]);

				opCode(store_ps, tmpS, tVp);
				Vrho  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
				Vth   += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7]);

				opCode(store_ps, tmpS, tKp);
				Krho  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
				Kth   += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7]);

				opCode(store_ps, tmpS, Frho);
				Rrho  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
#else
				opCode(store_ps, tmpS, tGx);
				Gxrho += (double) (tmpS[0] + tmpS[2]);
				Gxth  += (double) (tmpS[1] + tmpS[3]);

				opCode(store_ps, tmpS, tGy);
				Gyrho += (double) (tmpS[0] + tmpS[2]);
				Gyth  += (double) (tmpS[1] + tmpS[3]);

				opCode(store_ps, tmpS, tGz);
				Gzrho += (double) (tmpS[0] + tmpS[2]);
				Gzth  += (double) (tmpS[1] + tmpS[3]);

				opCode(store_ps, tmpS, tVp);
				Vrho += (double) (tmpS[0] + tmpS[2]);
				Vth  += (double) (tmpS[1] + tmpS[3]);

				opCode(store_ps, tmpS, tKp);
				Krho += (double) (tmpS[0] + tmpS[2]);
				Kth  += (double) (tmpS[1] + tmpS[3]);

				opCode(store_ps, tmpS, Frho);
				Rrho += (double) (tmpS[0] + tmpS[2]);
#endif
}

//-----------------------------------------------------------------------------
// MASKED ENERGY
//-----------------------------------------------------------------------------

// if requested and required by having some element inside the mask!
			if ( (emask & EN_MASK) && (ups > 0) )
				{
#if	defined(__AVX512F__)
								opCode(store_ps, tmpS, opCode(mul_ps,tGx,Mask));
								GxrhoM += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
								GxthM  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7] + tmpS[9] + tmpS[11] + tmpS[13] + tmpS[15]);

								opCode(store_ps, tmpS, opCode(mul_ps,tGy,Mask));
								GyrhoM += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
								GythM  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7] + tmpS[9] + tmpS[11] + tmpS[13] + tmpS[15]);

								opCode(store_ps, tmpS, opCode(mul_ps,tGz,Mask));
								GzrhoM += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
								GzthM  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7] + tmpS[9] + tmpS[11] + tmpS[13] + tmpS[15]);

								opCode(store_ps, tmpS, opCode(mul_ps,tVp,Mask));
								VrhoM  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
								VthM   += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7] + tmpS[9] + tmpS[11] + tmpS[13] + tmpS[15]);

								opCode(store_ps, tmpS, opCode(mul_ps,tKp,Mask));
								KrhoM  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);
								KthM   += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7] + tmpS[9] + tmpS[11] + tmpS[13] + tmpS[15]);

								opCode(store_ps, tmpS, opCode(mul_ps,Frho,Mask));
								RrhoM  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6] + tmpS[8] + tmpS[10] + tmpS[12] + tmpS[14]);

#elif defined(__AVX__)
								opCode(store_ps, tmpS, opCode(mul_ps,tGx,Mask));
								GxrhoM += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
								GxthM  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7]);

								opCode(store_ps, tmpS, opCode(mul_ps,tGy,Mask));
								GyrhoM += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
								GythM  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7]);

								opCode(store_ps, tmpS, opCode(mul_ps,tGz,Mask));
								GzrhoM += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
								GzthM  += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7]);

								opCode(store_ps, tmpS, opCode(mul_ps,tVp,Mask));
								VrhoM  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
								VthM   += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7]);

								opCode(store_ps, tmpS, opCode(mul_ps,tKp,Mask));
								KrhoM  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
								KthM   += (double) (tmpS[1] + tmpS[3] + tmpS[5] + tmpS[7]);

								opCode(store_ps, tmpS, opCode(mul_ps,Frho,Mask));
								RrhoM  += (double) (tmpS[0] + tmpS[2] + tmpS[4] + tmpS[6]);
#else
								opCode(store_ps, tmpS, opCode(mul_ps,tGx,Mask));
								GxrhoM += (double) (tmpS[0] + tmpS[2]);
								GxthM  += (double) (tmpS[1] + tmpS[3]);

								opCode(store_ps, tmpS, opCode(mul_ps,tGy,Mask));
								GyrhoM += (double) (tmpS[0] + tmpS[2]);
								GythM  += (double) (tmpS[1] + tmpS[3]);

								opCode(store_ps, tmpS, opCode(mul_ps,tGz,Mask));
								GzrhoM += (double) (tmpS[0] + tmpS[2]);
								GzthM  += (double) (tmpS[1] + tmpS[3]);

								opCode(store_ps, tmpS, opCode(mul_ps,tVp,Mask));
								VrhoM += (double) (tmpS[0] + tmpS[2]);
								VthM  += (double) (tmpS[1] + tmpS[3]);

								opCode(store_ps, tmpS, opCode(mul_ps,tKp,Mask));
								KrhoM += (double) (tmpS[0] + tmpS[2]);
								KthM  += (double) (tmpS[1] + tmpS[3]);

								opCode(store_ps, tmpS, opCode(mul_ps,Frho,Mask));
								RrhoM  += (double) (tmpS[0] + tmpS[2]);
#endif
				} //end masked energy
			} //end for loop
		} //end parallel

		eRes[RH_GRX]  = Gxrho*o2;
		eRes[TH_GRX]  = Gxth *o2;
		eRes[RH_GRY]  = Gyrho*o2;
		eRes[TH_GRY]  = Gyth *o2;
		eRes[RH_GRZ]  = Gzrho*o2;
		eRes[TH_GRZ]  = Gzth *o2;
		eRes[RH_POT]  = Vrho *lZ;
		eRes[TH_POT]  = Vth  *zQ;
		eRes[RH_KIN]  = Krho *.5*iz2;
		eRes[TH_KIN]  = Kth  *.5*iz2;
		eRes[RH_RHO]  = Rrho;

		eRes[RH_GRXM] = GxrhoM*o2;
		eRes[TH_GRXM] = GxthM *o2;
		eRes[RH_GRYM] = GyrhoM*o2;
		eRes[TH_GRYM] = GythM *o2;
		eRes[RH_GRZM] = GzrhoM*o2;
		eRes[TH_GRZM] = GzthM *o2;
		eRes[RH_POTM] = VrhoM *lZ;
		eRes[TH_POTM] = VthM  *zQ;
		eRes[RH_KINM] = KrhoM *.5*iz2;
		eRes[TH_KINM] = KthM  *.5*iz2;
		eRes[RH_RHOM] = RrhoM;

		eRes[MM_NUMM] = nummask;


//LogOut("Energy %f %f %f %f %f\n",  eRes[RH_GRX],  eRes[RH_GRY],  eRes[RH_GRZ],  eRes[RH_KIN],  eRes[RH_POT]);
//LogOut("Energy %f %f %f %f %f\n",  eRes[RH_GRXM],  eRes[RH_GRYM],  eRes[RH_GRZM],  eRes[RH_KINM],  eRes[RH_POTM]);
//LogOut("Energy %f %f %f %f %f\n",  eRes[TH_GRX],  eRes[TH_GRY],  eRes[TH_GRZ],  eRes[TH_KIN],  eRes[TH_POT]);
//LogOut("Energy %f %f %f %f %f\n",  eRes[TH_GRXM],  eRes[TH_GRYM],  eRes[TH_GRZM],  eRes[TH_KINM],  eRes[TH_POTM]);

} //end loop single precision

#undef	_MData_
#undef	step
}


void	energyCpu	(Scalar *field, const double delta2, const double LL, const double aMass2, void *eRes, const double shift, const VqcdType VQcd, const EnType mapmask)
{
#ifdef USE_2DCYL
	/* The cylindrical kernel uses ordinary interleaved (rho,z) indexing.
	 * Measurements may arrive folded from another CPU routine, so establish
	 * the layout required by this kernel before addressing neighbours. */
	if (field->Folded()) {
		Folder munge(field);
		munge(UNFOLD_ALL);
	}
#endif

	PropParms ppar; /*R, ood2, LL, aMass2, Lx, Lz, Vo, Vf, field, eRes, shift*/
	ppar.Ng     = field->getNg();
	ppar.Lx     = field->Length();;
	ppar.Lz     = field->Depth();;
	ppar.Tz     = field->TotalDepth();
	ppar.PC     = field->getCO();
	ppar.PCp    = field->getCOp();
	ppar.R      = *field->RV();
	ppar.frw    = field->BckGnd()->Frw();

	ppar.ood2a  = 0.25/delta2;
	ppar.lambda = LL;
	ppar.massA2 = aMass2;
	ppar.Rpp    = field->BckGnd()->Rp(*field->zV())*(ppar.R); /* this is R' */

	ppar.Vo    = field->getNg()*field->Surf();
	ppar.Vf    = ppar.Vo + field->Size();
	ppar.Vt    = field->eSize();

	const bool map  = (mapmask & EN_MAP);
	const bool mask = (mapmask & EN_MASK);

	// reset m2 because only the masked points will be plot
	if (mapmask == EN_MAPMASK)
		memset (field->m2Cpu(), 0, field->DataSize()*field->Size());

	field->exchangeGhosts(FIELD_M);

LogMsg(VERB_HIGH,"[eCpu] Called %d and SD status contains MASK %d",mapmask, ( field->sDStatus() & SD_MASK));LogFlush();

	/* templates */

	/* Only defined PQ1, PQ2, PQ3
		QCDC, QCDV, QCD2, QCD0 (cosine, variant, N=2, 0)
		QCD1 uses QCDC
		QCDL is not defined yet
		*/

#define CASE_(pote,ene) \
case ene: \
	energyKernelXeon<pote,ene>(field->mCpu(), field->vCpu(), field->m2Cpu(), ppar, field, eRes, shift); \
break;

#ifdef USE_2DCYL
#undef CASE_
#define CASE_(pote,ene) \
case ene: \
	energyKernelXeon2Dcyl<pote,ene>(field->mCpu(), field->vCpu(), field->m2Cpu(), ppar, field, eRes, shift); \
break;
#endif

#define CASE_MULTIE_(pote2) \
switch (mapmask){ \
CASE_(pote2,EN_ENE) \
CASE_(pote2,EN_MAP) \
CASE_(pote2,EN_MASK) \
CASE_(pote2,EN_ENEMASK) \
CASE_(pote2,EN_MAPMASK) \
CASE_(pote2,EN_ENEMAPMASK) \
}



	if (!field->LowMem()) {

		switch (VQcd & V_TYPE) {
			default:
				LogError("Potential not recognized, falling back to PQ1 QCDcos");
			case	V_QCD1_PQ1:
			case	V_QCDC_PQ1:
				CASE_MULTIE_(V_QCDC_PQ1)
			break;

			case	V_QCDV_PQ1:
				CASE_MULTIE_(V_QCDV_PQ1)
			break;

			case	V_QCD2_PQ1:
				CASE_MULTIE_(V_QCD2_PQ1)
			break;

			case	V_QCD0_PQ1:
				CASE_MULTIE_(V_QCD0_PQ1)
			break;

			case	V_QCD1_PQ2:
			case	V_QCDC_PQ2:
				CASE_MULTIE_(V_QCDC_PQ2)
			break;

			case	V_QCDV_PQ2:
				CASE_MULTIE_(V_QCDV_PQ2)
			break;

			case	V_QCD2_PQ2:
				CASE_MULTIE_(V_QCD2_PQ2)
			break;

			case	V_QCD0_PQ2:
				CASE_MULTIE_(V_QCD0_PQ2)
			break;

			case	V_QCD1_PQ3:
			case	V_QCDC_PQ3:
				CASE_MULTIE_(V_QCDC_PQ3)
			break;

			case	V_QCDV_PQ3:
				CASE_MULTIE_(V_QCDV_PQ3)
			break;

			case	V_QCD2_PQ3:
				CASE_MULTIE_(V_QCD2_PQ3)
			break;

			case	V_QCD0_PQ3:
				CASE_MULTIE_(V_QCD0_PQ3)
			break;
			}

	} else if (field->LowMem())
	{
		LogError ("Error: can't produce energy map with lowmem, will compute only averages");

#define CASE2_(pote,ene, ene2) \
case ene: \
case ene2: \
	energyKernelXeon<pote,ene>(field->mCpu(), field->vCpu(), field->m2Cpu(), ppar, field, eRes, shift); \
break;

#ifdef USE_2DCYL
#undef CASE2_
#define CASE2_(pote,ene, ene2) \
case ene: \
case ene2: \
	energyKernelXeon2Dcyl<pote,ene>(field->mCpu(), field->vCpu(), field->m2Cpu(), ppar, field, eRes, shift); \
break;
#endif

#define CASE2_MULTIE_(pote2) \
switch (mapmask){ \
CASE2_(pote2,EN_ENE,EN_MAP) \
CASE2_(pote2,EN_MASK,EN_ENEMASK) \
CASE2_(pote2,EN_MAPMASK,EN_ENEMAPMASK) \
}

		switch (VQcd & V_TYPE) {
			default:
				LogError("Potential not recognized, falling back to VQcd1");
				case	V_QCD1_PQ1:
				case	V_QCDC_PQ1:
					CASE2_MULTIE_(V_QCDC_PQ1)
				break;

				case	V_QCDV_PQ1:
					CASE2_MULTIE_(V_QCDV_PQ1)
				break;

				case	V_QCD2_PQ1:
					CASE2_MULTIE_(V_QCD2_PQ1)
				break;

				case	V_QCD0_PQ1:
					CASE2_MULTIE_(V_QCD0_PQ1)
				break;

				case	V_QCD1_PQ2:
				case	V_QCDC_PQ2:
					CASE2_MULTIE_(V_QCDC_PQ2)
				break;

				case	V_QCDV_PQ2:
					CASE2_MULTIE_(V_QCDV_PQ2)
				break;

				case	V_QCD2_PQ2:
					CASE2_MULTIE_(V_QCD2_PQ2)
				break;

				case	V_QCD0_PQ2:
					CASE2_MULTIE_(V_QCD0_PQ2)
				break;

				case	V_QCD1_PQ3:
				case	V_QCDC_PQ3:
					CASE2_MULTIE_(V_QCDC_PQ3)
				break;

				case	V_QCDV_PQ3:
					CASE2_MULTIE_(V_QCDV_PQ3)
				break;

				case	V_QCD2_PQ3:
					CASE2_MULTIE_(V_QCD2_PQ3)
				break;

				case	V_QCD0_PQ3:
					CASE2_MULTIE_(V_QCD0_PQ3)
				break;

				}
	}

}
