#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <complex>
#include <cmath>
#include <algorithm>
#include <utility>
#include <fstream>
#include <sstream>
#include <string>
#include <limits>
#include <stdexcept>

#include "enum-field.h"
#include "scalar/scalarField.h"
#include "scalar/scaleField.h"
#include "scalar/normField.h"
#include "scalar/normCore.h"
#include "scalar/theta2Cmplx.h"
#include "gen/momConf.h"
#include "gen/confKM.h"
#include "gen/kmfunctions.h"
#include "gen/randXeon.h"
#include "gen/anystringXeon.h"
#include "gen/smoothXeon.h"
#include "gen/prepropa.h"
#include "io/readWrite.h"
#include "propagator/propXeon.h"
#include "scalar/folder.h"

#ifdef	USE_GPU
	#include <cuda.h>
	#include <cuda_runtime.h>
	#include <cuda_device_runtime_api.h>
	//#include "kernelParms.cuh"
	#include "gen/momGpu.h"
	#include "gen/randGpu.h"
	#include "gen/smoothGpu.h"
	#include "propagator/propGpu.h"
#endif

#include "utils/utils.h"
#include "fft/fftCode.h"
// #include "utils/pad.h"

class	ConfGenerator
{
	private:

	Cosmos	*myCosmos;
	Scalar	*axionField;

	ConfType cType;

	size_t	kMax;
	size_t	sIter;

	double	kCrt;
	double	alpha;

	int	index;

	public:

		 ConfGenerator(Cosmos *myCosmos, Scalar *field);
		~ConfGenerator() {};

	void	 runCpu	();
	void	 runGpu	();
	void	 runXeon	();

	void   confsmooth(Cosmos *myCosmos, Scalar *field);
	void   conflola(Cosmos *myCosmos, Scalar *field);
	void   confcole(Cosmos *myCosmos, Scalar *field);
	void   confspax(Cosmos *myCosmos, Scalar *field);
	void   conftkac(Cosmos *myCosmos, Scalar *field);
	void   confthermal(Cosmos *myCosmos, Scalar *field);
	void	 confstring(Cosmos *myCosmos, Scalar *axionField);
	void	 confstring2(Cosmos *myCosmos, Scalar *axionField);
	void   confKM(Cosmos *myCosmos, Scalar *field);
	// void   confapr(Cosmos *myCosmos, Scalar *field);

	void   putxi(double xit, bool kspace);
	double anymean(FieldIndex ftipo);

	void   susum(FieldIndex from, FieldIndex to);
	void   mulmul(FieldIndex from, FieldIndex to);
	void   axby(FieldIndex from, FieldIndex to, double a, double b);

};

ConfGenerator::ConfGenerator(Cosmos *myCosmos, Scalar *field) : myCosmos(myCosmos), axionField(field)
{
}

using namespace std;
using namespace profiler;

void	ConfGenerator::runGpu	()
{
#ifdef	USE_GPU
	LogMsg (VERB_HIGH, "Random numbers will be generated on host");

	Profiler &prof = getProfiler(PROF_GENCONF);

	string	momName ("MomConf");
	string	randName("Random");
	string	smthName("Smoother");

	IcData ic = myCosmos->ICData();
	cType = ic.cType;

	switch (cType)
	{
		default:
		case CONF_NONE:
		break;

		case CONF_READ:
		readConf (myCosmos, &axionField, index);
		break;

		case CONF_TKACHEV: {
			// TODO THIS WILL NOT WORK
			LogError("Configuration Tkachev in GPU not ready!");
			auto &myPlan = AxionFFT::fetchPlan("Init"); // now transposed
			prof.start();
			MomParms mopa;
			mopa.kMax = kMax;
			mopa.kCrt = kCrt;
			mopa.mocoty = MOM_MFLAT;
			mopa.cmplx = true;
			momConf(axionField, mopa);
			prof.stop();
			prof.add(momName, 14e-9*axionField->Size(), axionField->Size()*axionField->DataSize()*1e-9);
			myPlan.run(FFT_BCK);
			axionField->transferDev(FIELD_M);
/*			FIXME See below
			if (!myCosmos->Mink()){
				cudaMemcpy (axionField->vGpu(), static_cast<char *> (axionField->mGpu()) + axionField->DataSize()*axionField->Surf(), axionField->DataSize()*axionField->Size(), cudaMemcpyDeviceToDevice);
				scaleField (axionField, FIELD_M, *axionField->zV());
			}
			axionField->transferCpu(FIELD_MV);
*/
		}
		break;

		case CONF_KMAX: {
			LogError("Configuration KMAX in GPU not ready! check FFT plans");
			auto &myPlan = AxionFFT::fetchPlan("Init"); // now transposed
			prof.start();
			MomParms mopa;
				mopa.kMax = kMax;
				mopa.kCrt = kCrt;
				mopa.mocoty = MOM_MEXP2;
				mopa.cmplx = true;
			momConf(axionField, mopa);
			prof.stop();
			prof.add(momName, 14e-9*axionField->Size(), axionField->Size()*axionField->DataSize()*1e-9);
			myPlan.run(FFT_BCK);

			axionField->transferDev(FIELD_M);
			normaliseField(axionField, FIELD_M);

/*			FIXME See below
			if (!myCosmos->Mink()){
				// possible fix needed
				cudaMemcpy (axionField->vGpu(), static_cast<char *> (axionField->mGpu()) + axionField->DataSize()*axionField->Surf(), axionField->DataSize()*axionField->Size(), cudaMemcpyDeviceToDevice);
				scaleField (axionField, FIELD_M, *axionField->RV());
			}
			axionField->transferCpu(FIELD_MV);
*/
		}
		break;

		case CONF_SMOOTH:
		prof.start();
		ic.fieldindex = FIELD_M;
		randConf (axionField,ic);
		prof.stop();
		prof.add(randName, 0., axionField->Size()*axionField->DataSize()*1e-9);
		axionField->transferDev(FIELD_M);

		prof.start();
		smoothGpu (axionField, sIter, alpha);
		prof.stop();
		prof.add(smthName, 18.e-9*axionField->Size()*sIter, 8.e-9*axionField->Size()*axionField->DataSize()*sIter);

		if (smvarType != CONF_SAXNOISE)
			normaliseField(axionField, FIELD_M);
		break;
	}


	if ((cType != CONF_READ) && (cType != CONF_NONE)) {

		if (!myCosmos->Mink()) {
			PropParms ppar;
			ppar.R      = *axionField->RV();
			ppar.ood2a  = 1./(axionField->Delta()*axionField->Delta());;
			ppar.lambda = axionField->LambdaP();
			uint	  S    = axionField->Surf();
			uint	  V    = axionField->Size();
			uint	  Vo   = S;
			uint	  Vf   = V+S;
			cudaMemcpy(axionField->vGpu(), static_cast<char *> (axionField->mGpu()) + axionField->DataSize()*axionField->Surf(), axionField->DataSize()*axionField->Size(), cudaMemcpyDeviceToDevice);
			scaleField(axionField, FIELD_M, *axionField->RV());
			axionField->exchangeGhosts(FIELD_M);
			propagateGpu(axionField->mGpu(), axionField->vGpu(), axionField->mGpu(), ppar, ppar.R, 1.0, 0.0, Vo, Vf,
				   axionField->BckGnd()->QcdPot() & V_TYPE, axionField->Precision(), 512, 1, 1, ((cudaStream_t *)axionField->Streams())[2]);
					// FIXME --> xDefaultBlockGpu, yDefaultBlockGpu, zDefaultBlockGpu, ((cudaStream_t *)axionField->Streams())[2]);
		}

		axionField->transferCpu(FIELD_MV);
	}
#else
	LogError ("Gpu support not built");
	exit(1);
#endif
}





using namespace std;
using namespace profiler;

void	ConfGenerator::runCpu	()
{
	Profiler &prof = getProfiler(PROF_GENCONF);

	string	momName ("MomConf");
	string	randName("Random");
	string	smthName("Smoother");

	/* Ic conditions were fed into myCosmos and the axion field */
	IcData ic = myCosmos->ICData();
	cType = ic.cType;

	LogMsg(VERB_NORMAL,"\n");
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.icdrule  %d",ic.icdrule  );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.preprop  %d",ic.preprop  );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.icstudy  %d",ic.icstudy  );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.prepstL  %f",ic.prepstL  );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.prepcoe  %f",ic.prepcoe  );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.pregammo %f",ic.pregammo );
	LogMsg(VERB_NORMAL,"[sca] myCosmos.ic.prelZ2e  %f",ic.prelZ2e  );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.prevtype %d",ic.prevtype );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.normcore %d",ic.normcore );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.alpha    %f",ic.alpha    );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.siter    %d",ic.siter    );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.kcr      %f",ic.kcr      );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.kMax     %d",ic.kMax     );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.mode0    %f",ic.mode0    );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.kickalpha%f",ic.kickalpha);
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.zi       %f",ic.zi       );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.logi     %f",ic.logi     );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.cType    %d",ic.cType    );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.smvarTy  %d",ic.smvarType);
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.mocoty   %d",ic.mocoty   );
	LogMsg(VERB_NORMAL,"[gen] myCosmos.ic.randommom   %d",ic.randommom   );
	LogMsg(VERB_NORMAL, "[gen] cType is %d",cType);

	switch (cType)
	{
		case CONF_NONE:
		break;

		case CONF_READ:
		readConf (myCosmos, &axionField, index);
		break;

		case CONF_LOLA:
			conflola(myCosmos,axionField);
		break;

		case CONF_COLE:
			confcole(myCosmos,axionField);
		break;

		case CONF_SPAX:
			confspax(myCosmos,axionField);
		break;

		case CONF_KM:
			confKM(myCosmos,axionField);
		break;

		case CONF_TKACHEV:
			conftkac(myCosmos,axionField);
		break;

		case CONF_THERMAL:
			confthermal(myCosmos,axionField);
		break;

		case CONF_STRING:
			confstring2(myCosmos,axionField);
		break;

		case CONF_SMOOTH:
			confsmooth(myCosmos,axionField);
		break;

		// case CONF_APR:
		// 	confapr(myCosmos,axionField);
		// break;

		case CONF_KMAX: {
			LogMsg(VERB_NORMAL,"[GEN] CONF_KMAX started!\n ");
			LogFlush();
			AxionFFT::initPlan (axionField, FFT_CtoC_MtoM,  FFT_FWDBCK, "InitKMAX");
			auto &myPlan = AxionFFT::fetchPlan("InitKMAX");
			prof.start();

			// LogOut("[GEN] momConf with kMax %zu kCrit %f!\n ", kMax, kCrt);

			MomParms mopa;
				mopa.kMax = ic.kMax;
				mopa.kCrt = ic.kcr;
				mopa.mocoty = ic.mocoty;
				mopa.cmplx = true;
				mopa.mp = axionField->mStart();
			momConf(axionField, mopa);

			LogFlush();
			prof.stop();
			prof.add(momName, 14e-9*axionField->Size(), axionField->Size()*axionField->DataSize()*1e-9);
			myPlan.run(FFT_BCK);
			normaliseField(axionField, FIELD_M);
			if (myCosmos->ICData().normcore)
				normCoreField	(axionField);
		}
		axionField->setFolded(false);
		break;

		case CONF_VILGOR:{
			LogMsg(VERB_NORMAL,"\n ");
			LogMsg(VERB_NORMAL,"[GEN] CONF_VILGOR started! ");
			AxionFFT::initPlan (axionField, FFT_CtoC_MtoM, FFT_FWDBCK, "InitVilgor");
			auto &myPlan = AxionFFT::fetchPlan("InitVilgor");  // now transposed

			double LALA = axionField->BckGnd()->Lambda();

			LogMsg(VERB_NORMAL,"[GEN] Current Msa() = %f",axionField->Msa());

			// logi = log ms/H is taken to be zInit (which was input in command line)
			LogMsg(VERB_NORMAL,"[GEN] zV %f zi %f logi %f",*axionField->zV(), ic.zi, ic.logi);

			double xit;
			if (axionField->LambdaT() == LAMBDA_Z2) // Strictly valid only for LamZ2e = 2.0
				xit = (249.48 + 38.8431*ic.logi + 1086.06* ic.logi*ic.logi)/(21775.3 + 3665.11*ic.logi)  ;
			else // We use this as a nice approximation (for low logi)
				xit = (249.48 + 38.8431*ic.logi + 1086.06* ic.logi*ic.logi)/(21775.3 + 3665.11*ic.logi)  ;
				// (9.31021 + 1.38292e-6*logi + 0.713821*logi*logi)/(42.8748 + 0.788167*logi);

			/*This is the expression that follows from the definition of xi*/
			double nN3 = (6.0*xit*axionField->Delta()*axionField->Delta()/ic.zi/ic.zi);
			double nc = sizeN*std::sqrt((nN3/4.7)*pow(1.-pow(nN3,1.5),-1./1.5));
			// LogOut("[GEN] estimated nN3 = %f -> n_critical = %f!",nN3,nc);
			LogMsg(VERB_NORMAL,"[GEN] xit(logi)= %f estimated nN3 = %f -> n_critical = %f!",xit, nN3, nc);

			LogMsg(VERB_NORMAL,"[GEN] sIter %d!",ic.siter);

			if (ic.siter == 1) {
				nN3 = min(ic.kcr*nN3,1.0);
				nc = sizeN*std::sqrt((nN3/4.7)*pow(1.-pow(nN3,1.5),-1./1.5));
				// LogOut("[GEN] estimated nN3 = %f -> n_critical = %f!",nN3,nc);
				LogMsg(VERB_NORMAL,"[GEN] Input kcr %f > modifies to nN3 = %f -> n_critical = %f!",ic.kcr, nN3,nc);
			} else if (ic.siter == 2) {
			// add random noise in the initial time ~ random in xi (not really)
				double r = 0 ;
				int myRank = commRank();

				if (myRank == 0) {
					std::random_device rd;
					std::mt19937 mt(rd());
					std::uniform_real_distribution<double> dist(-1.0, 1.0);
					// srand (static_cast <unsigned> (time(0)));
					r = dist(mt);
				}

				MPI_Bcast (&r, sizeof(double), MPI_BYTE, 0, MPI_COMM_WORLD);
				commSync();
				// printf("hello from rank %d, r = %f\n",myRank,r);

				nN3 = min(pow(ic.kcr,r)*nN3,1.0); ;
				nc = sizeN*std::sqrt((nN3/4.7)*pow(1.-pow(nN3,1.5),-1./1.5));
				LogMsg(VERB_NORMAL,"[GEN] random,kCrit %f,%f,%f > modifies to nN3 = %f -> n_critical = %f!",r, ic.kcr,pow(ic.kcr,r), nN3,nc);
			}

			LogMsg(VERB_NORMAL,"[GEN] momConf with kMax %d kcr %f! momConf %d\n ",sizeN,nc,ic.mocoty);
			prof.start();
			MomParms mopa;
				mopa.kMax = sizeN;
				mopa.kCrt = nc;
				mopa.mocoty = ic.mocoty;
				mopa.cmplx = true;
				mopa.mp = axionField->mStart();
			momConf(axionField, mopa);

			prof.stop();
			prof.add(momName, 14e-9*axionField->Size(), axionField->Size()*axionField->DataSize()*1e-9);
			axionField->setFolded(false);

			myPlan.run(FFT_BCK);

			normaliseField(axionField, FIELD_M);

			if (!myCosmos->Mink() && !ic.preprop) {
				if (myCosmos->ICData().normcore)
					normCoreField	(axionField);
				memcpy	   (axionField->vCpu(), static_cast<char *> (axionField->mStart()), axionField->DataSize()*axionField->Size());
				if ( !(ic.kickalpha == 0.0) )
					scaleField (axionField, FIELD_V, 1.0+ic.kickalpha);
				scaleField (axionField, FIELD_M, *axionField->RV());
			}

			if (ic.preprop) {
				/* Go back in time the preprop factor*/
				*axionField->zV() /= ic.prepcoe; // now z <zi
				axionField->updateR();
				LogMsg(VERB_NORMAL,"[GEN] prepropagator, jumped back in time to %f",*axionField->zV());

				/* Although this is weird it is included in the prepropagator */
				// if (myCosmos->ICData().normcore)
				// 	normCoreField	(axionField);
				// memcpy	   (axionField->vCpu(), static_cast<char *> (axionField->mStart()), axionField->DataSize()*axionField->Size());
				// scaleField (axionField, FIELD_M, *axionField->RV());

				prepropa2  (axionField);
			}

		}
		break;

		case CONF_VILGORK: {
			LogMsg(VERB_NORMAL,"[GEN] CONF_VILGORk started! ");
			AxionFFT::initPlan (axionField, FFT_CtoC_MtoM, FFT_FWDBCK, "InitVilgorK");
			auto &myPlan = AxionFFT::fetchPlan("InitVilgorK");

			double LALA = axionField->BckGnd()->Lambda();
			if (preprop) {
					axionField->BckGnd()->SetLambda(LALA*prepcoe*prepcoe);
					LogOut("[GEN] Mira qe cambio LL %f -> %f\n",LALA,axionField->BckGnd()->Lambda());
			}

			double msafromLL = sqrt(2*axionField->BckGnd()->Lambda())*axionField->Delta();
			LogMsg(VERB_NORMAL,"[GEN] msa %f and msa = %f",msafromLL,axionField->Msa());

			// logi = log ms/H is taken to be zInit (which was input in command line)
			LogMsg(VERB_NORMAL,"[GEN] zV %f zInit %f ",*axionField->zV(), zInit);
			double logi = *axionField->zV();

			// such a logi and msa give a different initial time! redefine
			*axionField->zV() = (axionField->Delta())*exp(logi)/msafromLL;
			axionField->updateR();
			LogMsg(VERB_NORMAL,"[GEN] time reset to z=%f to start with kappa(=logi)=%f",*axionField->zV(), logi);

			double xit = (249.48 + 38.8431*logi + 1086.06* logi*logi)/(21775.3 + 3665.11*logi)  ;

			/* if prepropagator this number increases */
			double nN3 = (6.0*xit*msafromLL*msafromLL*exp(-2.0*logi));
			double nc = sizeN*std::sqrt((nN3/4.7)*pow(1.-pow(nN3,1.5),-1./1.5));
			// LogOut("[GEN] estimated nN3 = %f -> n_critical = %f!",nN3,nc);
			LogMsg(VERB_NORMAL,"[GEN] xit(logi)= %f estimated nN3 = %f -> n_critical = %f!",xit, nN3, nc);

			LogMsg(VERB_NORMAL,"[GEN] sIter %d!",ic.siter);

			if (ic.siter == 1) {
				nN3 = min(ic.kcr*nN3,1.0);
				nc = sizeN*std::sqrt((nN3/4.7)*pow(1.-pow(nN3,1.5),-1./1.5));
				// LogOut("[GEN] estimated nN3 = %f -> n_critical = %f!",nN3,nc);
				LogMsg(VERB_NORMAL,"[GEN] kCrit %f > modifies to nN3 = %f -> n_critical = %f!",ic.kcr, nN3,nc);
			} else if (ic.siter > 1) {
			// add random noise in the initial time ~ random in xi (not really)
				double r = 0 ;
				int myRank = commRank();

				if (myRank == 0) {
					std::random_device rd;
					std::mt19937 mt(rd());
					std::uniform_real_distribution<double> dist(-1.0, 1.0);
					// srand (static_cast <unsigned> (time(0)));
					r = dist(mt);
				}

				MPI_Bcast (&r, sizeof(double), MPI_BYTE, 0, MPI_COMM_WORLD);
				commSync();
				// printf("hello from rank %d, r = %f\n",myRank,r);

				nN3 = min(pow(kCrit,r)*nN3,1.0); ;
				nc = sizeN*std::sqrt((nN3/4.7)*pow(1.-pow(nN3,1.5),-1./1.5));
				LogMsg(VERB_NORMAL,"[GEN] random,kCrit %f,%f,%f > modifies to nN3 = %f -> n_critical = %f!",r, kCrit,pow(kCrit,r), nN3,nc);
			}

			LogMsg(VERB_NORMAL,"[GEN] momConf with kMax %d kCrit %f!\n ",sizeN,nc);
			prof.start();
			MomParms mopa;
				mopa.kMax = sizeN;
				mopa.kCrt = nc;
				mopa.mocoty = MOM_MEXP2;
				mopa.cmplx = true;
				mopa.mp = axionField->mStart();
			momConf(axionField, mopa);

			prof.stop();
			prof.add(momName, 14e-9*axionField->Size(), axionField->Size()*axionField->DataSize()*1e-9);
			axionField->setFolded(false);

			myPlan.run(FFT_BCK);

			normaliseField(axionField, FIELD_M);
			if (myCosmos->ICData().normcore)
				normCoreField	(axionField);

			if (!myCosmos->Mink()) {

				double	   lTmp = axionField->BckGnd()->Lambda()/((*axionField->RV()) * (*axionField->RV()));
				double	   ood2 = 1./(axionField->Delta()*axionField->Delta());
				auto	   S  = axionField->Surf();
				auto	   V  = axionField->Size();
				auto	   Vo = S;
				auto	   Vf = V+S;
				double   hzi = *axionField->zV()/2.0;

				memcpy	   (axionField->vCpu(), static_cast<char *> (axionField->mStart()), axionField->DataSize()*axionField->Size());
				scaleField (axionField, FIELD_M, *axionField->RV());
			}

			if (preprop) {
				if (pregammo == 0.0) {
					prepropa  (axionField);
					axionField->BckGnd()->SetLambda(LALA);
					double zsave = *axionField->zV();
					double rsave = 1/(*axionField->RV());

					/* travel back in time to have the originally hoped for value of logi */
					*axionField->zV() = (axionField->Delta())*exp(logi)/axionField->Msa();
					axionField->updateR();

					double ska = *axionField->RV()*rsave;
					size_t vol = axionField->Size();

					if (axionField->Precision() == FIELD_DOUBLE) {
						rsave *= (1-ska);
						std::complex<double> *mi = static_cast<std::complex<double> *>(axionField->mStart());
						std::complex<double> *vi = static_cast<std::complex<double> *>(axionField->vCpu());

						#pragma omp parallel for schedule(static)
						for (size_t idx=0; idx < vol; idx++)
							vi[idx] = vi[idx]*ska + mi[idx]*rsave;

						scaleField (axionField, FIELD_M, ska);
					} else {
						float skaf = (float) ska;
						float rsavef = rsave*(1-skaf);
						std::complex<float> *mi = static_cast<std::complex<float> *>(axionField->mStart());
						std::complex<float> *vi = static_cast<std::complex<float> *>(axionField->vCpu());

						#pragma omp parallel for schedule(static)
						for (size_t idx=0; idx < vol; idx++)
							vi[idx] = vi[idx]*skaf + mi[idx]*rsavef;

						scaleField (axionField, FIELD_M, skaf);
					}
				} // end damping-less cases
				else if (pregammo > 0.0)
				{
					axionField->BckGnd()->SetLambda(LALA);
					relaxrho(axionField);
				}
			}

		}

		break;

		case CONF_VILGORS: {
			LogMsg(VERB_NORMAL,"[GEN] CONF_VILGORs started!\n ");
			prof.start();
			ic.fieldindex = FIELD_M;
			randConf (axionField,ic);
			prof.stop();
			prof.add(randName, 0., axionField->Size()*axionField->DataSize()*1e-9);

			// logi = log ms/H is taken to be zInit (which was input in command line)
			// number of iterations needed = 0.8/(#/N^3)
			// desired 0.8/(#/N^3) is 6*xi(logi)*msa^2*exp(-2logi)
			double logi = std::log(std::sqrt(axionField->SaxionMassSq())*(*axionField->RV())*(*axionField->RV()));
			//*axionField->zV() = (axionField->Delta())*exp(logi)/axionField->Msa();
			//axionField->updateR();
			LogMsg(VERB_NORMAL,"[GEN] time reset to z=%f to start with kappa(=logi)=%f",*axionField->zV(), logi);

			double xit = (249.48 + 38.8431*logi + 1086.06* logi*logi)/(21775.3 + 3665.11*logi)  ;
			double nN3 = (6.0*xit*axionField->Msa()*axionField->Msa()*exp(-2.0*logi));
			int niter = (int) (0.8/nN3);
			LogMsg(VERB_NORMAL,"[GEN] estimated nN3 = %f -> n_iterations = %d!",nN3,niter);

			if (ic.siter == 1) {
				nN3 = min(kCrit*nN3,1.0);
				int niter = (int) (0.8/nN3);
				// LogOut("[GEN] estimated nN3 = %f -> n_critical = %f!",nN3,nc);
			LogMsg(VERB_NORMAL,"[GEN] kCrit %f > modifies to nN3 = %f -> n_iterations = %d!",kCrit, nN3,niter);
		} else if (ic.siter > 1) {
				// add random noise in the initial time ~ random in xi (not really)
				double r = 0 ;
				int  myRank   = commRank();
				if (myRank == 0) {
					std::random_device rd;
					std::mt19937 mt(rd());
					std::uniform_real_distribution<double> dist(-1.0, 1.0);
					// srand (static_cast <unsigned> (time(0)));
					r = dist(mt);
				}
				MPI_Bcast (&r, sizeof(double), MPI_BYTE, 0, MPI_COMM_WORLD);
				commSync();
				// printf("hello from rank %d, r = %f\n",myRank,r);

				nN3 = min(pow(kCrit,r)*nN3,1.0); ;
				int niter = (int) (0.8/nN3);
				LogMsg(VERB_NORMAL,"[GEN] random,kCrit %f,%f,%f > modifies to nN3 = %f -> n_iterations = %d!",r, kCrit,pow(kCrit,r), nN3,niter);
			}

			LogMsg(VERB_NORMAL,"[GEN] smoothXeon called with %d iterations and alpha = %f!",niter,alpha);
			if (niter>100) {
					LogMsg(VERB_NORMAL,"WARNING!! More than 100 iterations is not particularly efficient! update VILGOR algorithm to use FFTs!!\n");
			}


			prof.start();
			smoothXeon (axionField, niter, alpha);
			prof.stop();
			prof.add(smthName, 18.e-9*axionField->Size()*ic.siter, 8.e-9*axionField->Size()*axionField->DataSize()*ic.siter);

			normaliseField(axionField, FIELD_M);
			if (myCosmos->ICData().normcore)
				normCoreField	(axionField);
/*			FIXME	See below

			if (!myCosmos->Mink()){
			memcpy (axionField->vCpu(), static_cast<char *> (axionField->mStart()), axionField->DataSize()*axionField->Size());
			scaleField (axionField, FIELD_M, *axionField->RV());
			}
*/
			// initPropagator (pType, axionField, (axionField->BckGnd().QcdPot() & V_TYPE) | V_EVOL_RHO);
			// tunePropagator (axiona);
			// if (int i ==0; i<10; i++ ){
			// 	dzaux = axion->dzSize(zInit);
			// 	propagate (axiona, dzaux);
			// }
		}
		axionField->setFolded(false);
		break;




	}


	if ( (cType == CONF_KMAX) || (cType == CONF_VILGORS) ) {
		LogMsg(VERB_NORMAL,"[GEN] final rescaling for KMAX/VILGORS!");
		if (!myCosmos->Mink()) {
			double	   lTmp = axionField->BckGnd()->Lambda()/((*axionField->RV()) * (*axionField->RV()));
			double	   ood2 = 1./(axionField->Delta()*axionField->Delta());
			memcpy     (axionField->vCpu(), static_cast<char *> (axionField->mStart()), axionField->DataSize()*axionField->Size());
			scaleField (axionField, FIELD_M, *axionField->RV());

			auto	   S  = axionField->Surf();
			auto	   V  = axionField->Size();
			auto	   Vo = S;
			auto	   Vf = V+S;
			double   hzi = *axionField->zV()/2.;

		}
	}
	LogMsg(VERB_NORMAL,"[GEN] done!");
}










/* Collection functions */

void	ConfGenerator::confsmooth(Cosmos *myCosmos, Scalar *axionField)
{
	Profiler &prof = getProfiler(PROF_GENCONF);
	string	randName("Random");
	string	smthName("Smoother");

	IcData ic = myCosmos->ICData();

	LogMsg(VERB_NORMAL,"\n ");
	LogMsg(VERB_NORMAL,"[GEN] CONF_SMOOTH started! ");

	double R  = *axionField->RV();
	double Rp = myCosmos->Rp(*axionField->zV());
	LogMsg(VERB_NORMAL,"[GEN] time %f scale factor R %f Rp %f ",*axionField->zV(),*axionField->RV(),Rp);

	/* Field m */
	prof.start();

	ic.fieldindex = FIELD_M;
	randConf (axionField,ic);

	/*exp new piece FIXME */
	// if (ic.smvarType == CONF_RAND)
	// if (ic.mode0 != 0.0){
	// 	ic.fieldindex = FIELD_V;
	// 	ic.smvarType = CONF_VELRAND;
	// 	randConf (axionField,ic);
	// 	mulmul(FIELD_M,FIELD_V);
	// 	ic.fieldindex = FIELD_M;
	// 	ic.smvarType = CONF_RAND;
	// }

	/* Field velocity */
	if (ic.smvarType == CONF_STRWAVE){
		ic.fieldindex = FIELD_V;
		ic.smvarType = CONF_THETAVEL;
		ic.kcr = 1.;
		randConf (axionField,ic);
		mulmul(FIELD_M,FIELD_V);
		ic.smvarType = CONF_STRWAVE;
	}

	prof.stop();
	prof.add(randName, 0., axionField->Size()*axionField->DataSize()*1e-9);

	if (ic.siter>0)
	{
		prof.start();
		smoothXeon (axionField, ic.siter, ic.alpha);
		prof.stop();
		prof.add(smthName, 18.e-9*axionField->Size()*ic.siter, 8.e-9*axionField->Size()*axionField->DataSize()*ic.siter);
	}

	if (!ic.preprop)
	{
		if ((ic.smvarType != CONF_SAXNOISE) && (ic.smvarType != CONF_PARRES))
			normaliseField(axionField, FIELD_M);

		if (myCosmos->ICData().normcore)
			normCoreField	(axionField);

		if (!myCosmos->Mink()) /* In Minkowski this is trivial */
			axby(FIELD_M,FIELD_V,Rp*R,R);

		if ( !(ic.kickalpha == 0.0) )
			scaleField (axionField, FIELD_V, 1.0+ic.kickalpha);

		if (!myCosmos->Mink()) /* In Minkowski this is trivial */
			scaleField (axionField, FIELD_M, *axionField->RV());
	}

	/*Note that prepropagation folds the field ;-)*/
	axionField->setFolded(false);


	if (ic.preprop) {
		/* Go back in time the preprop factor*/
		*axionField->zV() /= ic.prepcoe; // now z <zi
		axionField->updateR();
		LogMsg(VERB_NORMAL,"[GEN] prepropagator, jumped back in time to %f",*axionField->zV());
		prepropa2  (axionField);
	}
}





void	ConfGenerator::conflola(Cosmos *myCosmos, Scalar *axionField)
{

	IcData ic = myCosmos->ICData();

	LogMsg(VERB_NORMAL,"\n ");
	LogMsg(VERB_NORMAL,"[GEN] CONF_LOLA started! ");

	double LALA = axionField->BckGnd()->Lambda();

	LogMsg(VERB_NORMAL,"[GEN] Current Msa() = %f",axionField->Msa());
	LogMsg(VERB_NORMAL,"[GEN] zV %f zi %f logi %f",*axionField->zV(), ic.zi, ic.logi);

	double xit;
	double logit;
	if (ic.preprop) {
		double Rnow = axionField->Rfromct(ic.zi);
		double Rpre = axionField->Rfromct(ic.zi/ic.prepcoe);
		double prelz2e = ic.prelZ2e;
		double llp;
		if (axionField->LambdaT() == LAMBDA_FIXED) {
			llp = LALA;
		} else {
			llp = LALA/pow(Rnow,axionField->BckGnd()->LamZ2Exp());
		}
		double preLambdaP = llp/pow(Rpre/Rnow,prelz2e);
		logit = log(sqrt(2*preLambdaP)*Rpre*Rpre);
		LogMsg(VERB_NORMAL,"[GEN] logi jumped from %f to %f for prepropagator",ic.logi,logit);
		LogMsg(VERB_NORMAL,"[GEN] Ri %f Rpi %f llp %f LambdaP %f prelZ2e %f preLambdaP %f",Rnow,Rpre,llp,axionField->LambdaP(),prelz2e,preLambdaP);
	} else {
		logit = ic.logi;
	}
	if (axionField->LambdaT() == LAMBDA_Z2) // Strictly valid only for LamZ2e = 2.0
	  xit = (249.48 + 38.8431*logit + 1086.06*logit*logit)/(21775.3 + 3665.11*logit)  ;
	else // We use this as a nice approximation (for low logi)
	  xit = (249.48 + 38.8431*logit + 1086.06*logit*logit)/(21775.3 + 3665.11*logit)  ;
	  // (9.31021 + 1.38292e-6*logi + 0.713821*logi*logi)/(42.8748 + 0.788167*logi);
	if (ic.preprop) xit *= ic.prepcoe*ic.prepcoe;

	if (ic.siter == 1) {
		xit *= ic.kcr;
	} else if (ic.siter == 2) {
	// add random noise in the initial time ~ random in xi (not really)
	  double r = 0 ; int myRank = commRank();

	  if (myRank == 0) {
			std::random_device rd;
			std::mt19937 mt(rd());
			std::uniform_real_distribution<double> dist(-1.0, 1.0);
	    r = dist(mt);}

	  MPI_Bcast (&r, sizeof(double), MPI_BYTE, 0, MPI_COMM_WORLD);
	  commSync();
	  LogMsg(VERB_NORMAL,"[GEN] random %f,%f -> %f",r, ic.kcr, pow(ic.kcr,r));
	  xit *= pow(ic.kcr,r);
	}

	/* Creates the configuration with correct value of xit*/
	LogMsg(VERB_NORMAL,"[GEN] call putxi mode %d",ic.kMax);

	putxi(xit,ic.kMax);

	normaliseField(axionField, FIELD_M);

	if (!myCosmos->Mink() && !ic.preprop) {
	  if (myCosmos->ICData().normcore)
	    normCoreField	(axionField);
	  memcpy	   (axionField->vCpu(), static_cast<char *> (axionField->mStart()), axionField->DataSize()*axionField->Size());
	  if ( !(ic.kickalpha == 0.0) )
	    scaleField (axionField, FIELD_V, 1.0+ic.kickalpha);
	  scaleField (axionField, FIELD_M, *axionField->RV());
	}

	if (ic.preprop) {
	  /* Go back in time the preprop factor*/
	  *axionField->zV() /= ic.prepcoe; // now z <zi
	  axionField->updateR();
	  LogMsg(VERB_NORMAL,"[GEN] prepropagator, jumped back in time to %f",*axionField->zV());

	  /* Although this is weird it is included in the prepropagator */
	  // if (myCosmos->ICData().normcore)
	  // 	normCoreField	(axionField);
	  // memcpy	   (axionField->vCpu(), static_cast<char *> (axionField->mStart()), axionField->DataSize()*axionField->Size());
	  // scaleField (axionField, FIELD_M, *axionField->RV());

	  prepropa2  (axionField);
	}
} // endconflola





void	ConfGenerator::confcole(Cosmos *myCosmos, Scalar *axionField)
{
	LogMsg(VERB_NORMAL,"\n ");
	LogMsg(VERB_NORMAL,"[GEN] CONF_COLE started! ");

	size_t VD = (axionField->DataSize())*(axionField->Size());

	/* Configuration is calculated with 1/(1+k2) and exp cut times correction
	kl = (2pi n /L)* l
	l in natural units is ct
	l modulated with kcr
		kl = n/ncrit -> ncrit = L/ [2pi(ct kcr)]
	exponential with ???
	*/

	if (axionField->LowMem()){
		LogError("[GEN] Problems in Lowmem! ");
		return;
	}

	AxionFFT::initPlan(axionField, FFT_CtoC_M2toM2, FFT_FWDBCK, "C2CM22M2");
	auto &myPlan = AxionFFT::fetchPlan("C2CM22M2");
	IcData ic = myCosmos->ICData();

	MomParms mopa;
		mopa.kMax = axionField->Length();
		mopa.kCrt = axionField->BckGnd()->PhysSize()/(6.283185307179586*(*axionField->zV())*ic.kcr);
		mopa.mocoty = MOM_COLE;
		mopa.cmplx = true;
	momConf(axionField, mopa);
	myPlan.run(FFT_BCK);

	char *mm = static_cast<char *>(axionField->mStart());
	char *vv = static_cast<char *>(axionField->vCpu());
	char *m2 = static_cast<char *>(axionField->m2Cpu());
	memmove	(mm, m2, VD);

	/* Instead of
	normaliseField(axionField, FIELD_M);
	*/
	double rhomean = anymean(FIELD_M);
	LogMsg(VERB_NORMAL,"[GEN] rhomean %.2f",rhomean);
	scaleField (axionField, FIELD_M, 1./rhomean);

	if (ic.normcore)
		normCoreField	(axionField);
	memcpy (vv, mm, VD);
	if ( !(ic.kickalpha == 0.0) )
		scaleField (axionField, FIELD_V, 1.0+ic.kickalpha);
	scaleField (axionField, FIELD_M, *axionField->RV());

	if (ic.extrav != 0.0){
		// extra noise in v!
			mopa.kMax = axionField->Length();
			mopa.kCrt = axionField->BckGnd()->PhysSize()/(6.283185307179586*(*axionField->zV())*ic.kcr);
			mopa.mocoty = MOM_KCOLE;
		momConf(axionField, mopa);
		myPlan.run(FFT_BCK);

		rhomean = anymean(FIELD_M2);
		LogMsg(VERB_NORMAL,"[GEN] M2 mean %.2f",rhomean);
		scaleField (axionField, FIELD_M2, ic.extrav/rhomean);
		susum	(FIELD_M2, FIELD_V);
	}

	LogMsg(VERB_NORMAL,"[GEN] CONF_COLE end! \n");
} // endconf cole




void	ConfGenerator::confspax(Cosmos *myCosmos, Scalar *axionField)
{
	Profiler &prof = getProfiler(PROF_GENCONF);
	LogMsg(VERB_NORMAL,"\n ");
	LogMsg(VERB_NORMAL,"[GEN] CONF_SPAX started! ");
	IcData ic = myCosmos->ICData();
	LogFlush();


	AxionFFT::initPlan (axionField, FFT_PSPEC_AX,  FFT_FWDBCK, "pSpecAx");

	size_t VD;
	if (myCosmos->ICData().fType == FIELD_AXION)
	{
		LogMsg(VERB_NORMAL,"[GEN] set field to axion! ");
		axionField->setField(FIELD_AXION);
		VD = (axionField->DataSize())*(axionField->Size());
	} else if (myCosmos->ICData().fType == FIELD_SAXION)
	{
		LogMsg(VERB_NORMAL,"[GEN] SPAX with saxion ... works? ");
	}

	LogMsg(VERB_NORMAL,"[GEN] Read data file! ");
	LogFlush();

	std::vector<double> mm,vv;
	{
			FILE *cacheFile = nullptr;
			if (((cacheFile  = fopen("./initialspectrum.dat", "r")) == nullptr)){
				printf("No initialspectrum.dat ! Exit!");
				exit(1);
			}
			else
			{					int ii = 0;
								double ma, va;
								while(!feof(cacheFile)){
										fscanf (cacheFile ,"%lf %lf", &ma, &va);
										LogMsg(VERB_PARANOID," m %.3e v %.3e !",ma,va);
										// printf(" m %.3e v %.3e ! ",ma,va);
										mm.push_back(ma);
										vv.push_back(va);
										ii++;
								}
			}
	}
	/* Generate axion in momentum space */
	prof.start();
	LogMsg(VERB_NORMAL,"[GEN] Create axion field! ");
	MomParms mopa;
		mopa.kMax = axionField->Length();
		// mopa.kMax = ic.kMax;
		mopa.kCrt = axionField->BckGnd()->PhysSize()/(6.283185307179586*(*axionField->zV())*ic.kcr);
		mopa.mocoty = MOM_SPAX;
		mopa.mfttab = mm;
		mopa.cmplx = false;
		mopa.randommom = ic.randommom;
		mopa.mp = axionField->m2Cpu();
		// we use ninfa.mode0 from commandline --mode0 (default 0 = False)
		// if mode0 = 0, all modes are random
		// if mode0 > 0, zero modes are exact
		if (ic.mode0 > 0)
			mopa.setmom0 = true;

	momConf(axionField, mopa);

	prof.stop();
	prof.add("momConf", 0., axionField->Size()*axionField->DataSize()*1e-9);

	/* iFFT */
	prof.start();
	LogMsg(VERB_NORMAL,"[GEN] fft! ");
	auto &myPlan = AxionFFT::fetchPlan("pSpecAx");
	myPlan.run(FFT_BCK);

	prof.stop();
	prof.add("fft", 0., axionField->Size()*axionField->DataSize()*1e-9);

	/* unpad */
	prof.start();

	LogMsg(VERB_NORMAL,"[GEN] unpad! ");
	size_t dl = axionField->Length()*axionField->Precision();
	size_t pl = (axionField->Length()+2)*axionField->Precision();
	size_t ss	= axionField->Length()*axionField->Depth();

	char *ms = static_cast<char *>(axionField->mStart());
	char *vs = static_cast<char *>(axionField->vCpu());
	char *m2 = static_cast<char *>(axionField->m2Cpu());

	for (size_t sl=0; sl<ss; sl++) {
		size_t	oOff = sl*dl;
		size_t	fOff = sl*pl;
		memmove	(ms+oOff, m2+fOff, dl);
	}

	prof.stop();
	prof.add("unpad", 0., axionField->Size()*axionField->DataSize()*1e-9);


	LogMsg(VERB_NORMAL,"[GEN] Create axion velocity! ");
	prof.start();
	mopa.mfttab = vv;
	momConf(axionField, mopa);
	prof.stop();
	prof.add("momConf v", 0., axionField->Size()*axionField->DataSize()*1e-9);


	LogMsg(VERB_NORMAL,"[GEN] fft! ");
	prof.start();

	myPlan.run(FFT_BCK);
	prof.stop();
	prof.add("fft", 0., axionField->Size()*axionField->DataSize()*1e-9);

/* unpad */
	LogMsg(VERB_NORMAL,"[GEN] unpad! ");
	prof.start();
	for (size_t sl=0; sl<ss; sl++) {
		size_t	oOff = sl*dl;
		size_t	fOff = sl*pl;
		memmove	(vs+oOff, m2+fOff, dl);
	}
	prof.stop();
	prof.add("unpad", 0., axionField->Size()*axionField->DataSize()*1e-9);



	/* If saxion was specified, convert axion only to saxion
	and add ... possibly ... string network
	*/

	if (myCosmos->ICData().fType == FIELD_SAXION)
	{
		LogMsg(VERB_NORMAL,"[GEN] CONF_SPAX SAXION MODE! \n");
		/* Now add strings a la "lola" (they go to m) */

		double logit = ic.logi;
		double xit = (249.48 + 38.8431*logit + 1086.06*logit*logit)/(21775.3 + 3665.11*logit)  ;
		if (ic.siter == 1)
			xit *= ic.kcr;

		memcpy	   (m2, ms, axionField->DataSize()*axionField->Size());

		if (xit > 0.0)
		{
			LogMsg(VERB_NORMAL,"[GEN] Creating string on top of SPAX! \n");
			/* moves ctheta to m2*/

			putxi(xit,ic.kMax);
			normaliseField(axionField, FIELD_M);
		}
		else{
			LogMsg(VERB_NORMAL,"[GEN] Creating no strings on top of SPAX! \n");

			IcData ico = axionField->BckGnd()->ICData();
			ico.fieldindex = FIELD_M;
			ico.mode0      = 0.0;
			ico.kcr        = 1.0;
			ico.cType      = CONF_SMOOTH;
			ico.smvarType  = CONF_MINICLUSTER;
			randConf (axionField,ico);
		}

		/* Build the scalar field merging the extra waves

		we have :
			strings in mStart, phi_s
			extra waves psi = theta*R in m2Cpu
			extra waves psi' = theta'*R+theta R' in vCpu
		we need :
			conformal scalar Phi = phi_s * exp(i theta) * R, theta = psi/R IN MSTART
			conformal velocity Phi' = phi_s * exp(i theta) = phi_s * exp(i theta) * (R' + i theta')
				theta' = psi'/R - theta R'/R
		psi' = (thetaR)' = theta'R + theta R'
		psi  = theta R
		Phi  = phi exp(I psi/R) R
		phi' = (rho'  + rho i theta')exp(I theta)
				 > (rho'  + rho i theta'+extra)exp(I (theta+extra))
*/
		size_t vol = axionField->Size();

		if (axionField->Precision() == FIELD_SINGLE)
		{
				float R    = *axionField->RV();
				float Rp   = myCosmos->Rp(*axionField->zV());
				complex<float> *co_m = static_cast<complex<float>*>(axionField->mStart());
				complex<float> *co_v = static_cast<complex<float>*>(axionField->vCpu());
				float *f_m  = static_cast<float*>(axionField->m2Cpu());
				float *f_v  = static_cast<float*>(axionField->vCpu());
				#pragma omp parallel for default(shared) schedule(static)
				for (size_t pidx = 0; pidx < vol; pidx++){
					size_t idx = vol-pidx-1;
					float theta  = f_m[idx]/R;
					float thetap = f_v[idx]/R-theta*Rp;
					co_m[idx] = co_m[idx]*exp(complex<float>(0.0,theta))*R;
					co_v[idx] = complex<float>(Rp,thetap)*co_m[idx];
				}
			}
			else
			{
				double R    = *axionField->RV();
				double Rp   = myCosmos->Rp(*axionField->zV());
				complex<double> *co_m = static_cast<complex<double>*>(axionField->mStart());
				complex<double> *co_v = static_cast<complex<double>*>(axionField->vCpu());
				double *f_m  = static_cast<double*>(axionField->m2Cpu());
				double *f_v  = static_cast<double*>(axionField->vCpu());
				#pragma omp parallel for default(shared) schedule(static)
				for (size_t pidx = 0; pidx < vol; pidx++){
					size_t idx = vol-pidx-1;
					float theta  = f_m[idx]/R;
					float thetap = f_v[idx]/R-theta*Rp;
					co_m[idx] = co_m[idx]*exp(complex<double>(0.0,theta))*R;
					co_v[idx] = complex<double>(Rp,thetap)*co_m[idx];
				}
			}
		/* Normalise cores? */
		if (myCosmos->ICData().normcore)
			normCoreField	(axionField);
	}
	LogMsg(VERB_NORMAL,"[GEN] CONF_SPAX end! \n");
} // endconf spectrum axions


namespace
{
bool readKmHomogeneousIC(const char *fileName, double (&values)[4])
{
	std::ifstream input(fileName);
	std::string thetaText, thetaPrimeText, epsilonText, epsilonPrimeText;
	if (!(input >> thetaText >> thetaPrimeText >> epsilonText >> epsilonPrimeText))
		return false;

	try
	{
		auto parseNumber = [](const std::string &text) {
			size_t used = 0;
			const long double number = std::stold(text, &used);
			if (used != text.size())
				throw std::invalid_argument("trailing characters");
			return number;
		};

		long double theta;
		if (thetaText.rfind("pi-", 0) == 0 || thetaText.rfind("PI-", 0) == 0)
			theta = std::acos(static_cast<long double>(-1.0))
			      - parseNumber(thetaText.substr(3));
		else
			theta = parseNumber(thetaText);

		values[0] = static_cast<double>(theta);
		values[1] = static_cast<double>(parseNumber(thetaPrimeText));
		values[2] = static_cast<double>(parseNumber(epsilonText));
		values[3] = static_cast<double>(parseNumber(epsilonPrimeText));
	}
	catch (const std::exception &)
	{
		return false;
	}

	return std::all_of(std::begin(values), std::end(values),
	                   [](double value) { return std::isfinite(value); });
}

bool readKmLegacyZeroMode(const char *fileName, double &psi, double &psiPrime)
{
	std::ifstream input(fileName);
	std::string line;
	while (std::getline(input, line))
	{
		const size_t first = line.find_first_not_of(" \t\r\n");
		if (first == std::string::npos || line[first] == '#')
			continue;

		std::istringstream row(line);
		double k = 0.0;
		if (!(row >> k >> psi >> psiPrime))
			return false;
		return std::isfinite(k) && std::abs(k) <= 1.0e-14
		    && std::isfinite(psi) && std::isfinite(psiPrime);
	}
	return false;
}
}

/* Kinetic-misalignment initial conditions.
 *
 * KM takes only the initial conformal time and the homogeneous axion state
 * (Theta, Theta', epsilon, epsilon') from ic.dat.  The epsilon pair is used
 * near the hilltop to avoid cancellation in Theta=pi-epsilon.  All
 * inhomogeneous adiabatic perturbations then follow from the primordial
 * spectrum and the transfer functions in gen/kmfunctions.h.  For backward
 * compatibility, linear-only runs may instead obtain the homogeneous state
 * from the k=0 row of initialspectrum.dat when no valid ic.dat is present.
 *
 * There are three operating paths:
 *
 *  1. Linear-mode initialization (linmodevol): replicate the radial k list on
 *     every MPI rank and initialize Psi_k, Psi'_k and Phi_k(0).  Phi_k and
 *     Phi'_k at later times are obtained analytically from Phi_k(0).  No
 *     three-dimensional field or FFT is produced in this path.
 *
 *  2. Analytic 3D initialization: momConf visits every lattice momentum and
 *     evaluates Psi_k and Psi'_k at that exact k.  With USE_GRAV it also fills
 *     Phi_k and Phi'_k using the same random Fourier realization.  The four
 *     Fourier grids are inverse transformed sequentially through m2.  Before
 *     the inverse transform, Psi/Psi' are converted to Theta/Theta' when the
 *     Scalar requests angular rather than conformal storage.
 *
 *  3. 3D initialization from evolved linear modes (kmFromLinearModes):
 *     momConf interpolates the evolved radial Psi_k and Psi'_k amplitudes.
 *     This interpolation is unavoidable and may be inaccurate for poorly
 *     sampled subhorizon oscillations.  Gravity is not interpolated: Phi_k and
 *     Phi'_k are still evaluated analytically at each exact lattice momentum.
 *     The selected 3D representation is applied after interpolation.
 *
 * The homogeneous k=0 axion mode is handled separately in every path, while
 * the primordial gravitational k=0 perturbation is set to zero.
 */
void	ConfGenerator::confKM(Cosmos *myCosmos, Scalar *axionField)
{
	Profiler &prof = getProfiler(PROF_GENCONF);
	LogMsg(VERB_NORMAL,"\n ");
	LogMsg(VERB_NORMAL,"[GEN] CONF_KM Kinetic Misalignment started! ");
	IcData ic = myCosmos->ICData();
	LogFlush();

	const bool fromLinearModes = ic.kmFromLinearModes;
	const bool prepareLinearModes = ic.linmodevol && !fromLinearModes;
	const bool paxionFromLinearModes = fromLinearModes && axionField->PaxionMode();
	if (paxionFromLinearModes)
		axionField->transferModesCpu();

	if (myCosmos->ICData().fType == FIELD_AXION)
	{
		LogMsg(VERB_NORMAL,"[GEN] set field to axion! ");
		axionField->setField(FIELD_AXION);
	} else if (myCosmos->ICData().fType == FIELD_SAXION)
	{
		LogMsg(VERB_NORMAL,"[GEN] KM with saxion ... danger of spillover! ");
	}

	const double eta = *axionField->zV();
	const double R = *axionField->RV();
	const double conformalHubble = axionField->BckGnd()->Rp(eta);
	const double L = axionField->BckGnd()->PhysSize();
	const double k0 = 2.0*M_PI/L;
	const double modeScale = std::max(1.0, ic.kmModeScale);
	const double radialKStep = k0/modeScale;

	double psiZero;
	double psiPrimeZero;
	double thetaZero;
	double thetaPrimeZero;
	double epsilonZero;
	double epsilonPrimeZero;
	if (fromLinearModes)
	{
		if (axionField->NModes() == 0 || axionField->m_aCpu() == nullptr
		    || axionField->v_aCpu() == nullptr)
		{
			LogError("[confKM] Evolved linear modes were requested but are not allocated");
			exit(1);
		}
		psiZero = static_cast<const double *>(axionField->m_aCpu())[0];
		psiPrimeZero = static_cast<const double *>(axionField->v_aCpu())[0];
		if (paxionFromLinearModes)
		{
			/* These two slots are Re(Upsilon_0), Im(Upsilon_0), not Psi/Psi'.
			 * The theta variables are deliberately unused in this branch. */
			thetaZero = thetaPrimeZero = 0.0;
			epsilonZero = epsilonPrimeZero = 0.0;
		}
		else
		{
			thetaZero = psiZero/R;
			thetaPrimeZero = (psiPrimeZero - conformalHubble*psiZero)/R;
			if (axionField->Conformal())
			{
				epsilonZero = std::acos(-1.0) - thetaZero;
				epsilonPrimeZero = -thetaPrimeZero;
			}
			else
			{
				/* kini evolves this redundant pair specifically to retain hilltop
				 * displacements below the precision of pi-Theta. */
				epsilonZero = *axionField->epsilonV();
				epsilonPrimeZero = *axionField->epsilonPV();
				thetaPrimeZero = -epsilonPrimeZero;
			}
		}
	}
	else
	{
		double homogeneousIC[4] = {};
		double legacyZeroMode[2] = {};
		int icSource = 0;
		if (commRank() == 0)
		{
			if (readKmHomogeneousIC("ic.dat", homogeneousIC))
				icSource = 1;
			else if (prepareLinearModes
			         && readKmLegacyZeroMode("initialspectrum.dat",
			                                 legacyZeroMode[0], legacyZeroMode[1]))
				icSource = 2;
		}
		MPI_Bcast(&icSource, 1, MPI_INT, 0, MPI_COMM_WORLD);
		if (icSource == 0)
		{
			LogError("[confKM] Could not read the four-column homogeneous state from ic.dat%s",
			         prepareLinearModes ? " or the k=0 row from initialspectrum.dat" : "");
			exit(1);
		}

		if (icSource == 2)
		{
			MPI_Bcast(legacyZeroMode, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
			psiZero = legacyZeroMode[0];
			psiPrimeZero = legacyZeroMode[1];
			thetaZero = psiZero/R;
			thetaPrimeZero = (psiPrimeZero - conformalHubble*psiZero)/R;
			epsilonZero = std::acos(-1.0) - thetaZero;
			epsilonPrimeZero = -thetaPrimeZero;
			LogMsg(VERB_NORMAL,
			       "[confKM] Legacy linear input: using the k=0 row of initialspectrum.dat for the homogeneous state; nonzero modes are generated analytically");
		}
		else
		{
			MPI_Bcast(homogeneousIC, 4, MPI_DOUBLE, 0, MPI_COMM_WORLD);

			/* epsilon is authoritative close to the hilltop, where pi-Theta loses
			 * precision.  Theta and Theta' remain in the file as human-readable
			 * redundant values and as a consistency check. */
			epsilonZero = homogeneousIC[2];
			epsilonPrimeZero = homogeneousIC[3];
			thetaZero = std::acos(-1.0) - epsilonZero;
			thetaPrimeZero = -epsilonPrimeZero;
			const double thetaTolerance = 64.0*std::numeric_limits<double>::epsilon()
			                            *std::max(1.0, std::abs(thetaZero));
			const double derivativeTolerance = 64.0*std::numeric_limits<double>::epsilon()
			                                 *std::max(1.0, std::abs(thetaPrimeZero));
			if (std::abs(homogeneousIC[0] - thetaZero) > thetaTolerance
			    || std::abs(homogeneousIC[1] - thetaPrimeZero) > derivativeTolerance)
			{
				LogMsg(VERB_NORMAL,
				       "[confKM] WARNING: Theta inputs differ from the epsilon pair; using Theta=pi-epsilon and Theta'=-epsilonPrime");
			}

			/* As in kini, ic.dat specifies the homogeneous state at tau=1.  For
			 * an earlier automatic start, back-evolve the massless kinetic
			 * solution epsilon' proportional to R^-2 in radiation domination. */
			if (eta > 0.0 && eta < 1.0)
			{
				const long double tau = static_cast<long double>(eta);
				const long double epsilonOne = static_cast<long double>(epsilonZero);
				const long double epsilonPrimeOne =
					static_cast<long double>(epsilonPrimeZero);
				epsilonZero = static_cast<double>(
					epsilonOne + epsilonPrimeOne*(1.0L - 1.0L/tau));
				epsilonPrimeZero = static_cast<double>(epsilonPrimeOne/(tau*tau));
				thetaZero = std::acos(-1.0) - epsilonZero;
				thetaPrimeZero = -epsilonPrimeZero;
				LogMsg(VERB_NORMAL,
				       "[confKM] Back-evolved tau=1 homogeneous IC to tau=%.8g",
				       eta);
			}

			psiZero = R*thetaZero;
			psiPrimeZero = R*(thetaPrimeZero + conformalHubble*thetaZero);
		}
	}
	const double velocityScale = !paxionFromLinearModes && conformalHubble != 0.0
	                           ? R*thetaPrimeZero/conformalHubble : 0.0;

	const bool derivedK1 = myCosmos->UeC()
	                    && std::isfinite(myCosmos->K1Mpc())
	                    && myCosmos->K1Mpc() > 0.0;
	const double k1Mpc = derivedK1 ? myCosmos->K1Mpc() : KM::amnesiaK1Mpc;
	const double primordialPhiNorm =
		KM::primordialPhiBoxNormalization(L, k1Mpc);

	if (!fromLinearModes)
	{
		int kmTableReady = 1;
		if (commRank() == 0)
			kmTableReady = KM::writeTable(KM::tableFile) ? 1 : 0;
		MPI_Bcast(&kmTableReady, 1, MPI_INT, 0, MPI_COMM_WORLD);
		commSync();
		if (!kmTableReady)
		{
			LogError("[confKM] Could not write %s", KM::tableFile);
			exit(1);
		}
	}

	if (prepareLinearModes)
	{
		const double maximumLatticeShell = std::sqrt(3.0)
		                                 *double(axionField->Length()/2 - 1);
		const size_t requestedModeCount = ic.kmModeCount > 0
			? ic.kmModeCount
			: static_cast<size_t>(std::ceil(maximumLatticeShell*modeScale)) + 2;
		axionField->setNModes(requestedModeCount);
		axionField->setModes();
		const size_t modeCount = axionField->NModes();
		const std::vector<KM::Transfer> transfers = KM::radialTransfers(
			0.0, radialKStep, modeCount, eta);

		double *psiModes = static_cast<double *>(axionField->m_aCpu());
		double *psiPrimeModes = static_cast<double *>(axionField->v_aCpu());
		double *psiWorkspace = static_cast<double *>(axionField->m2_aCpu());
		double *phiZeroModes = static_cast<double *>(axionField->g_aCpu());
		double *waveNumberModes = static_cast<double *>(axionField->k_Cpu());
		double *waveNumberSquaredModes = static_cast<double *>(axionField->k2_Cpu());

		for (size_t localMode = 0; localMode < modeCount; ++localMode)
		{
			const double k = radialKStep*double(localMode);
			waveNumberModes[localMode] = k;
			waveNumberSquaredModes[localMode] = k*k;
			if (localMode == 0)
			{
				psiModes[localMode] = psiZero;
				psiPrimeModes[localMode] = psiPrimeZero;
				psiWorkspace[localMode] = psiZero;
				phiZeroModes[localMode] = 0.0;
				continue;
			}
			const KM::Transfer &transfer = transfers[localMode];
			const double phiZero = primordialPhiNorm
			                     *std::pow(k, KM::primordialKExponent);
			phiZeroModes[localMode] = phiZero;
			psiModes[localMode] = velocityScale*phiZero*transfer.value;
			psiPrimeModes[localMode] = velocityScale*phiZero*(k/KM::sqrtThree)
			                         *transfer.derivative;
			psiWorkspace[localMode] = psiModes[localMode];
		}

		*axionField->epsilonV() = epsilonZero;
		*axionField->epsilonPV() = epsilonPrimeZero;
		LogMsg(VERB_NORMAL,
		       "[confKM] Prepared %zu replicated analytical KM modes at tau %.8g with Delta k %.8g (scale %.8g per lattice interval); no 3D field requested",
		       modeCount, eta, radialKStep, modeScale);
		return;
	}

	/* Linear evolution always uses Psi.  The 3D field may instead use the
	 * angular variable q=Theta-n*pi; MOM_KM converts every nonzero Fourier
	 * mode below and these values provide the matching homogeneous mode. */
	const bool conformalField = paxionFromLinearModes || axionField->Conformal();
	const double storedZero = paxionFromLinearModes ? psiZero : conformalField
	                        ? psiZero
	                        : (1.0-double(axionField->ThetaShift()))*M_PI-epsilonZero;
	const double storedPrimeZero = paxionFromLinearModes ? psiPrimeZero
	                             : conformalField ? psiPrimeZero : thetaPrimeZero;
	std::vector<double> mm(1, storedZero);
	std::vector<double> vv;
	if (fromLinearModes)
	{
		const size_t modeCount = axionField->NModes();
		const double *psiModes = static_cast<const double *>(axionField->m_aCpu());
		const double *psiPrimeModes = static_cast<const double *>(axionField->v_aCpu());
		mm.assign(psiModes, psiModes + modeCount);
		vv.assign(psiPrimeModes, psiPrimeModes + modeCount);
		mm[0] = storedZero;
	}

	AxionFFT::initPlan(axionField, FFT_PSPEC_AX, FFT_FWDBCK, "pSpecAx");
	/* Generate axion in momentum space */
	prof.start();
	LogMsg(VERB_NORMAL,"[GEN] Create KM axion field! ");
	MomParms mopa;
		mopa.kMax = axionField->Length();
		/* we need to calculate the phase w eta = sqrt(k^2+mAR^2)eta
		k^2eta^2 = (2pi eta/L)^2 x (nx^2+ny^2+nz^3)
		(mAReta)^2
		thus we pass 3 parameters
		kcrit = (2pi /L)^2
		mass  = (mAR)^2
		ct    = eta*/

		const bool interpolatesOscillatoryModes = fromLinearModes;
		const double radialPhaseStep = std::abs(radialKStep*eta);
		const double maximumShell = std::sqrt(3.0)
		                          *std::max(0.0, 0.5*axionField->Length() - 1.0);
		if (interpolatesOscillatoryModes && maximumShell*radialPhaseStep > 1.0)
		{
			LogMsg(VERB_NORMAL,
			       "[confKM] WARNING: %s are linearly interpolated in |k| in the subhorizon oscillatory regime (max k*eta = %.3g; phase step per radial bin %.3g). Errors may be large unless this step is much smaller than one.",
			       "psi/psi'", maximumShell*radialPhaseStep,
			       radialPhaseStep);
		}

	std::vector<double> kmTableStorage;
	const size_t fftBytes = axionField->Length()*axionField->Depth()
	                      *(axionField->Length()+2)*axionField->Precision();

	if (!fromLinearModes)
		kmTableStorage.resize(2*KM::tableSize);

#ifdef USE_GRAV
	const size_t gravityCapacity = axionField->eSize()*axionField->Precision();
	if (fftBytes > gravityCapacity)
	{
		LogError("[confKM] Gravity storage is too small for the padded FFT (%zu > %zu bytes)",
		         fftBytes, gravityCapacity);
		exit(1);
	}

	mopa.gp = axionField->gravCpu();
	mopa.gpp = axionField->gravPCpu();
#endif

	if (!fromLinearModes)
	{
		int kmTableLoaded = KM::loadTable(KM::tableFile, kmTableStorage.data(),
		                                  kmTableStorage.size()*sizeof(double)) ? 1 : 0;
		int kmTableLoadedEverywhere = 0;
		MPI_Allreduce(&kmTableLoaded, &kmTableLoadedEverywhere, 1, MPI_INT,
		              MPI_MIN, MPI_COMM_WORLD);
		if (!kmTableLoadedEverywhere)
		{
			LogError("[confKM] Could not load %s into the KM transfer workspace",
			         KM::tableFile);
			exit(1);
		}
	}

	mopa.kmPsiTable = kmTableStorage.empty() ? nullptr : kmTableStorage.data();
	mopa.kmPsiPrimeXTable = kmTableStorage.empty()
	                       ? nullptr : kmTableStorage.data() + KM::tableSize;
	mopa.kmPhiNorm = primordialPhiNorm;
	mopa.kmPhiKExponent = KM::primordialKExponent;
	mopa.kmVelocity = velocityScale;
	mopa.kmAnalyticIc = !fromLinearModes;
	mopa.kmModeScale = modeScale;
	mopa.kmConformal = conformalField;
	mopa.kmScaleFactor = R;
	mopa.kmConformalHubble = conformalHubble;

		double par1 = k0*k0;
		double par2 = axionField->AxionMassSq()*R*R;
		mopa.kCrt  = par1;
		mopa.mass2 = par2;
		mopa.ct    = eta;
		mopa.mocoty = MOM_KM;          // specific filling modes
		mopa.mfttab = std::move(mm);   // table of mode amplitudes
		if (fromLinearModes)
			mopa.vfttab = std::move(vv); // evolved mode velocities at the same time
		mopa.k0     = storedPrimeZero;  // homogeneous velocity in the selected representation
		mopa.cmplx = false;            // we will do R2C
		mopa.randommom = ic.randommom; // amplitudes/phases randomised
		mopa.mp = axionField->m2Cpu(); // for ctheta
		mopa.vp = axionField->vCpu();  // for ctheta'
		mopa.setmom0 = true;

	momConf(axionField, mopa);
	LogMsg(VERB_NORMAL, "[confKM] Generated 3D m/v as %s%s",
	       paxionFromLinearModes ? "Re(Upsilon)/Im(Upsilon)"
	                              : conformalField ? "Psi/Psi'" : "Theta/Theta'",
	       (!paxionFromLinearModes && !conformalField)
	           ? " with an integer-pi zero-mode shift" : "");

	prof.stop();
	prof.add("momConf", 0., axionField->Size()*axionField->DataSize()*1e-9);

	/* iFFT */
	prof.start();
	LogMsg(VERB_NORMAL,"[GEN] fft! ");
	auto &myPlan = AxionFFT::fetchPlan("pSpecAx");
	myPlan.run(FFT_BCK);

	prof.stop();
	prof.add("fft", 0., axionField->Size()*axionField->DataSize()*1e-9);

	/* unpad */
	prof.start();

	LogMsg(VERB_NORMAL,"[GEN] unpad ctheta to mStart! ");
	size_t dl = axionField->Length()*axionField->Precision();
	size_t pl = (axionField->Length()+2)*axionField->Precision();
	size_t ss	= axionField->Length()*axionField->Depth();

	char *ms = static_cast<char *>(axionField->mStart());
	char *vs = static_cast<char *>(axionField->vCpu());
	char *m2 = static_cast<char *>(axionField->m2Cpu());

	for (size_t sl=0; sl<ss; sl++) {
		size_t	oOff = sl*dl;
		size_t	fOff = sl*pl;
		memmove	(ms+oOff, m2+fOff, dl);
	}

	prof.stop();
	prof.add("unpad", 0., axionField->Size()*axionField->DataSize()*1e-9);


	LogMsg(VERB_PARANOID,"[GEN] move ctheta' to m2! ");
		// Lx/commSize()*Tz*(Lx>>1)+1)*2*axionField->Precision();
		// see momconf
		// = ss*pl;
	memmove(m2,vs,ss*pl); // we move modes to m2 to make FFT

	LogMsg(VERB_NORMAL,"[GEN] fft! ");
	prof.start();

	myPlan.run(FFT_BCK);
	prof.stop();
	prof.add("fft", 0., axionField->Size()*axionField->DataSize()*1e-9);

/* unpad */
	LogMsg(VERB_NORMAL,"[GEN] unpad! ");
	prof.start();
	for (size_t sl=0; sl<ss; sl++) {
		size_t	oOff = sl*dl;
		size_t	fOff = sl*pl;
		memmove	(vs+oOff, m2+fOff, dl);
	}
	if (paxionFromLinearModes)
	{
		/* FIELD_PAXION keeps a ghosted imaginary field.  The axion Fourier
		 * workspace above is unghosted, so place it exactly as axionToPaxion
		 * does before changing the public field type. */
		memmove(vs + axionField->getNg()*axionField->Surf()*axionField->Precision(),
		        vs, axionField->Size()*axionField->Precision());
		axionField->setField(FIELD_PAXION);
		axionField->setPaxionMode(false);
	}

	#ifdef USE_GRAV
	LogMsg(VERB_NORMAL,"[confKM] Move Phi modes to m2, transform and unpad");
	memmove(m2, axionField->gravCpu(), fftBytes);
	myPlan.run(FFT_BCK);
	for (size_t sl=0; sl<ss; ++sl)
	{
		memmove(static_cast<char *>(axionField->gravStart()) + sl*dl,
		        m2 + sl*pl, dl);
	}

	LogMsg(VERB_NORMAL,"[confKM] Move Phi' modes to m2, transform and unpad");
	memmove(m2, axionField->gravPCpu(), fftBytes);
	myPlan.run(FFT_BCK);
	for (size_t sl=0; sl<ss; ++sl)
	{
		memmove(static_cast<char *>(axionField->gravPStart()) + sl*dl,
		        m2 + sl*pl, dl);
	}
	axionField->exchangeGravityGhosts(false);
	axionField->exchangeGravityGhosts(true);
#endif
	prof.stop();
	prof.add("unpad", 0., axionField->Size()*axionField->DataSize()*1e-9);


	/* If saxion was specified, convert axion only to saxion
	and add ... possibly ... string network
	*/

	LogMsg(VERB_NORMAL,"[GEN] CONF_KM end! \n");
} // endconf KINETIC MISALIGNMENT


void	ConfGenerator::conftkac(Cosmos *myCosmos, Scalar *axionField)
{
		std::complex<float> *ma = static_cast<std::complex<float>*>(axionField->mStart());
		std::complex<float> *va = static_cast<std::complex<float>*> (axionField->vCpu());
		std::complex<float> *m2 = static_cast<std::complex<float>*> (axionField->m2Cpu());

	IcData ic = myCosmos->ICData();

	LogMsg(VERB_NORMAL,"\n ");
	LogMsg(VERB_NORMAL,"[GEN] CONF_TKACHEV started!\n ");
	//these initial conditions make sense only for RD
	if (axionField->BckGnd()->Frw() != 1.0)
		{
			LogMsg(VERB_NORMAL,"[GEN] Tkachev Initial conditions only prepared for RD !\n ");
		}

	AxionFFT::initPlan (axionField, FFT_CtoC_MtoM, FFT_FWDBCK, "InitM");
	AxionFFT::initPlan (axionField, FFT_CtoC_VtoV, FFT_FWDBCK, "InitV");
	auto &myPlanM = AxionFFT::fetchPlan("InitM"); // now transposed
	auto &myPlanV = AxionFFT::fetchPlan("InitV"); // now transposed
	//probably the profiling has to be modified

	double kCritz = axionField->BckGnd()->PhysSize()/(6.283185307179586*(*axionField->zV()));
	LogMsg(VERB_NORMAL,"[GEN] kCrit changed according to initial time %f to kCrit %f !\n ", (*axionField->zV()),kCritz);

	// ft_theta' in M2, ft_theta in V
	MomParms mopa;
		mopa.kMax = ic.kMax;
		mopa.kCrt = kCritz;
		mopa.mocoty = MOM_MVSINCOS;
		mopa.cmplx = true;
		mopa.mp = axionField->mStart();
		mopa.vp = axionField->vStart();
	momConf(axionField, mopa);

	// LogOut("m %e %e \n", real(ma[0]), imag(ma[0]));
	// LogOut("v %e %e \n", real(va[0]), imag(va[0]));
	// LogOut("2 %e %e \n", real(m2[1]), imag(m2[1]));


	// The normalisation factor is
	// <theta^2> = pi^2*/3 - we use KCrit as a multiplicicative Factor
	// <theta^2> = 1/2 sum |~theta|^2 =1/2 4pi/3 nmax^3 <|~theta|^2>
	// <|~theta|^2> = pi^2*kCrit/3 * (3/2pi nmax^3)
	// <|~theta|> = sqrt(pi/2 kCrit/nmax^3)
	// and therefore we need to multiply theta and theta' by this factor (was 1)

	/* A better estimate ignoring modes in the corners of phase spaced
	and using that |~theta|^2 = constant^2 * (sin(k z)/kz)^2
	<theta^2> = 1/2 constant^2 4pi
	  	(1/2)(1/k0z)^3(kmax z - 0.5 sin(2 kmax z))
	note that the last term does indeed behave as kmax
	for kmax z < 1
	 */
	LogMsg(VERB_NORMAL,"kCrit %e kMax %d \n", ic.kcr, ic.kMax);
	// old naive version
	// double norma = std::sqrt(1.5707963*ic.kcr/(ic.kMax*ic.kMax*ic.kMax));
	// better version including mode decay inside horizon

	// better version adjust by hand

	/* Analytical estimate */
	// double norma = ic.kcr/std::sqrt(3.14159*kCritz*kCritz*kCritz*(ic.kMax/kCritz - 0.5*std::sin(2*ic.kMax/kCritz)));
  // LogMsg(VERB_NORMAL,"norma1 %e \n",norma);
	// scaleField (axionField, FIELD_V, norma);
	// norma /= (*axionField->zV());
	// scaleField (axionField, FIELD_M2, norma);
	// LogMsg(VERB_NORMAL,"norma2 %e \n",norma);

	// LogOut("m %e %e \n", real(ma[0]), imag(ma[0]));
	// LogOut("v %e %e \n", real(va[0]), imag(va[0]));
	// LogOut("2 %e %e \n", real(m2[1]), imag(m2[1]));

	myPlanM.run(FFT_BCK);
	myPlanV.run(FFT_BCK);
	// takes only the real parts and builds exp(itheta), ...
	// it builds
	double theta2_loco = 0;
	double theta2 = 0;
	if (axionField->Precision() == FIELD_SINGLE) {
		float* thets = static_cast<float*> (axionField->mStart());
		#pragma parallel for reduce(+:theta2)
		for (size_t idx = 0; idx < axionField->Size(); idx++)
		{
			theta2_loco += (double) pow(thets[2*idx],2);
		}
	} else {
		double* thets = static_cast<double*> (axionField->mStart());
		#pragma parallel for reduce(+:theta2)
		for (size_t idx = 0; idx < axionField->Size(); idx++)
		{
			theta2_loco += pow(thets[2*idx],2);
		}
	}
	MPI_Allreduce (&theta2_loco, &theta2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	// printf("theta2_loco %.2e\n",theta2_loco);

	theta2 /= (double) axionField->TotalSize();
	LogMsg(VERB_NORMAL,"theta2 is %.2e we will normalise to %.2e \n", theta2,M_PI*M_PI/3.0 * ic.kcr);

	double norma = M_PI/(std::sqrt(3*theta2/ic.kcr));

	LogMsg(VERB_NORMAL,"norma1 %e \n",norma);
	scaleField (axionField, FIELD_M, norma);
	norma /= (*axionField->zV());
	scaleField (axionField, FIELD_V, norma);
	LogMsg(VERB_NORMAL,"norma2 %e \n",norma);

	theta2Cmplx	(axionField);
	axionField->setFolded(false);
}



void	ConfGenerator::confthermal(Cosmos *myCosmos, Scalar *axionField)
{
		std::complex<float> *ma = static_cast<std::complex<float>*>(axionField->mStart());
		std::complex<float> *va = static_cast<std::complex<float>*> (axionField->vCpu());
		std::complex<float> *m2 = static_cast<std::complex<float>*> (axionField->m2Cpu());

	IcData ic = myCosmos->ICData();

	LogMsg(VERB_NORMAL,"\n ");
	LogMsg(VERB_NORMAL,"[GEN] CONF_THERMAL started!\n ");
	//these initial conditions make sense only for RD

	AxionFFT::initPlan (axionField, FFT_CtoC_MtoM, FFT_FWDBCK, "InitM");
	AxionFFT::initPlan (axionField, FFT_CtoC_VtoV, FFT_FWDBCK, "InitV");
	auto &myPlanM = AxionFFT::fetchPlan("InitM"); // now transposed
	auto &myPlanV = AxionFFT::fetchPlan("InitV");

	// ft_theta' in M2, ft_theta in V


	/* New stuff

	In the new Thermal ICs, RPQ = TR/v/sqrt(3) represents the temperature in
	units of VEV with the scale factor factored in that makes it almost constant
	to fill the Fourier modes, we need the exponential factors that contain
	energy/temperature, and w is measured in H1 units, not v. Effectively we need
	another parameter, which is H1/v, tradeable for v/Mpl up to dof.

	We use pTf = TR/k_max, the temperature in units of the maximum momentum,
	which allows to control directly where in the Bose-Einstein distribution is
	do we cut-off our distribution.

	we define
							pTf   = TR / (pi N/L)
	note that
							v/H1  = pTf pi N / sqrt(3) RPQ (L/eta1)
							v/Mpl = 0.033 / tauc / sqrt(g100) L/eta1 / N / pTf

	this way  w/T = sqrt( (2pi n /LR)^2 + m^2)/T
	is now    w/T = sqrt( n^2 + m^2R^2/k0^2) / TR/k0 )

	TR / k0 = TR  / (2pi/L) = pTf N / 2
	*/

	// Term controling T/v

	double RPQ  = axionField->BckGnd()->RPQ(); // in units of [TR/vsqrt(3)]
	double R    = *axionField->RV();
	double mS2  = 2*axionField->LambdaP()*( (RPQ > R) ? 0.5*(RPQ*RPQ-R*R) : R*R-RPQ*RPQ);
	double L   = axionField->BckGnd()->PhysSize();
	double N   = axionField->Length();
	double k0   = 2.0*M_PI/L;
	mS2 /= k0*k0; //mS is normalised to k0

	// Term controling T/H1 imput by pTf = kcr

	
	LogMsg(VERB_NORMAL,"[GEN] lambda %e"     , axionField->LambdaP());
	LogMsg(VERB_NORMAL,"[GEN] RPQ %.2f"      , RPQ);
	LogMsg(VERB_NORMAL,"[GEN] k0 (2pi/L) %e ", k0);
	LogMsg(VERB_NORMAL,"[GEN] mass/k0 %e"    , sqrt(mS2));
	LogMsg(VERB_NORMAL,"[GEN] pTf %.2f"      , ic.kcr);
	LogMsg(VERB_NORMAL,"[GEN] v/H1 = %.2f"   , ic.kcr* 3.1416 * axionField->Length()/(1.7 * RPQ * axionField->BckGnd()->PhysSize()));
	LogMsg(VERB_NORMAL,"[GEN] kMax = %d (Warning!, this is a new feature adjust ICs)"   , ic.kMax);

	MomParms mopa;
		mopa.kMax   = ic.kMax; // axionField->Length(); I changed this
		mopa.mass2  = mS2;
		mopa.k0     = k0;
		mopa.kCrt   = ic.kcr * N/2;
		mopa.mocoty = MOM_MVTHERMAL;
		mopa.cmplx  = true;
		mopa.mp = axionField->mStart();
		mopa.vp = axionField->vStart();
	momConf(axionField, mopa);

	myPlanM.run(FFT_BCK);
	myPlanV.run(FFT_BCK);
	// cphi' in m array

	/* Normalisation
	See the notes or the jupyter example for the justification */
	double norma1 = 3 * RPQ*RPQ / (pow(M_PI * ic.kcr * N,3));

	LogMsg(VERB_NORMAL,"L %e, norma1 %e \n",L, norma1);
	scaleField (axionField, FIELD_M, sqrt(norma1));

	double norma2 = 3 * RPQ*RPQ / (M_PI * ic.kcr * N * L * L);
	LogMsg(VERB_NORMAL,"L %e, norma2 %e \n",L, norma2);
	scaleField (axionField, FIELD_V, sqrt(norma2));


	axionField->setFolded(false);
}



/* Configuration string:
	reads a txt files with string coordinates, and calculates theta
	from the static solution to the KR field generated by the string

	we decompose
	theta = theta0(x,y,z)+theta1(y,z)+theta2(z)

	where
	partial_x theta_1 = 0
	partial_y theta_2 = 0

	1 - read string coordinates in N, not L
	2 - produce theta(k) as as explicit sum according to coordinates
	3 - iFT to calculate theta ()*/

void	ConfGenerator::confstring(Cosmos *myCosmos, Scalar *axionField)
{
	Profiler &prof = getProfiler(PROF_GENCONF);
	IcData ic = myCosmos->ICData();

	LogMsg(VERB_NORMAL,"\n ");
	LogMsg(VERB_NORMAL,"[GEN] CONF_STRING started!\n ");

	LogMsg(VERB_NORMAL,"[STR] Searching for string data file string.dat !");

	FILE *stringFile = nullptr;
	std::vector<double> xx,yy,zz;
	if (((stringFile  = fopen("./string.dat", "r")) == nullptr)){
		LogMsg(VERB_NORMAL,"[STR] none found ! ");
	}
	else
	{
		LogMsg(VERB_NORMAL,"[STR] Found ! ");
			int ii = 0;
			double xa, ya, za;
			while(!feof(stringFile)){
				fscanf (stringFile ,"%lf %lf %lf", &xa, &ya, &za);
				LogMsg(VERB_PARANOID," x,y,z %.2f %.2f %.2f !",xa, ya, za);
				xx.push_back(xa);
				yy.push_back(ya);
				zz.push_back(za);
				ii++;
			}
	}

	LogMsg(VERB_NORMAL,"[STR] Searching for center data file x0.dat !\n ");
	std::vector<double> x0;
	FILE *stringFile2 = nullptr;

	if (((stringFile2  = fopen("./x0.dat", "r")) == nullptr)){
		LogMsg(VERB_NORMAL,"[STR] none found! chosing default parameters !\n ");
		x0.push_back(axionField->Length()/2);
		x0.push_back(axionField->Length()/2);
		x0.push_back(0);
	}
	else
	{
		LogMsg(VERB_NORMAL,"[STR] Found !\n ");
			int ii = 0;
			double xa;
			while(!feof(stringFile2)){
				fscanf (stringFile2 ,"%lf", &xa);
				x0.push_back(xa);
				LogMsg(VERB_NORMAL," x0[%d] %.f",ii,x0[ii]);
				ii++;
			}
			LogMsg(VERB_NORMAL," x0,y0,z0 %.2f %.2f %.2f !",x0[0],x0[1],x0[2]);
	}

	/* Generate axion in momentum space */
	prof.start();
	LogMsg(VERB_NORMAL,"[GEN] Create FT of axion field ! ");
	MomParms mopa;
		mopa.kMax = axionField->Length();
		mopa.kCrt = ic.kcr;
		mopa.mocoty = MOM_STRING;
		mopa.cmplx = false;
		mopa.randommom = false;
		mopa.k0 = 2*M_PI/axionField->BckGnd()->PhysSize();
		mopa.mp = axionField->m2Cpu();
		mopa.xx = xx;
		mopa.yy = yy;
		mopa.zz = zz;
		mopa.x0 = x0;

	momConf(axionField, mopa);
	prof.stop();
	/* TODO wrong flops */
	prof.add("momConf", 0., axionField->Size()*axionField->DataSize()*1e-9);

	/* iFFT */
	prof.start();
	LogMsg(VERB_NORMAL,"[GEN] fft! ");
	auto &myPlan = AxionFFT::fetchPlan("pSpecAx");
	myPlan.run(FFT_BCK);

	prof.stop();
	prof.add("fft", 0., axionField->Size()*axionField->DataSize()*1e-9);

	/* unpad and complexify */
	prof.start();
	{
		LogMsg(VERB_NORMAL,"[GEN] unpad! ");
		size_t dl = axionField->Length()*axionField->Precision();
		size_t pl = (axionField->Length()+2)*axionField->Precision();
		size_t ss	= axionField->Length()*axionField->Depth();

		char *m2 = static_cast<char *>(axionField->m2Cpu());

		for (size_t sl=0; sl<ss; sl++) {
			size_t	oOff = sl*dl;
			size_t	fOff = sl*pl;
			memmove	(m2+oOff, m2+fOff, dl);
		}
	}
	prof.stop();
	prof.add("unpad", 0., axionField->Size()*axionField->DataSize()*1e-9);


	double norma = 1.0/pow(axionField->BckGnd()->PhysSize(),3);
	LogMsg(VERB_NORMAL,"L %e, norma %e ",axionField->BckGnd()->PhysSize(), norma);
	scaleField (axionField, FIELD_M2, norma);

	LogMsg(VERB_NORMAL,"theta to complex ");
	if (axionField->Precision() == FIELD_SINGLE) {
		float* m2 = static_cast<float*> (axionField->m2Cpu());
		complex<float>* mS = static_cast<complex<float>*> (axionField->mStart());
		#pragma parallel for
		for (size_t idx = 0; idx < axionField->Size(); idx++)
		{
			mS[idx] = exp(complex<float>(0,m2[idx]));
		}
	} else {
		double* m2 = static_cast<double*> (axionField->m2Cpu());
		complex<double>* mS = static_cast<complex<double>*> (axionField->mStart());
		#pragma parallel for
		for (size_t idx = 0; idx < axionField->Size(); idx++)
		{
			mS[idx] = exp(complex<double>(0,m2[idx]));
		}
	}

	axionField->setFolded(false);
	LogMsg(VERB_NORMAL,"[GEN] CONF_STRING ended! ");
}

void buildPeriodicLoopImages(
    const std::vector<double> &xs, const std::vector<double> &ys, const std::vector<double> &zs,
    const std::vector<int>    &eps,
    int numX, int numY, int numZ,
    double Lx, double Ly, double Lz,
    std::vector<double> &xs_out,
    std::vector<double> &ys_out,
    std::vector<double> &zs_out,
    std::vector<int>    &eps_out)
{
    const size_t N = xs.size();
    xs_out.clear(); ys_out.clear(); zs_out.clear(); eps_out.clear();

    const size_t copies = size_t(2*numX+1) * size_t(2*numY+1) * size_t(2*numZ+1);
    xs_out.reserve(N * copies);
    ys_out.reserve(N * copies);
    zs_out.reserve(N * copies);
    eps_out.reserve(N * copies);

    for (int dx = -numX; dx <= numX; ++dx)
    for (int dy = -numY; dy <= numY; ++dy)
    for (int dz = -numZ; dz <= numZ; ++dz) {
        const double sx = dx * Lx;
        const double sy = dy * Ly;
        const double sz = dz * Lz;

        for (size_t i = 0; i < N; ++i) {
            xs_out.push_back(xs[i] + sx);
            ys_out.push_back(ys[i] + sy);
            zs_out.push_back(zs[i] + sz);
            eps_out.push_back(eps[i]);
        }
    }
}

void	ConfGenerator::confstring2(Cosmos *myCosmos, Scalar *axionField)
{
	Profiler &prof = getProfiler(PROF_GENCONF);
	IcData ic = myCosmos->ICData();
	string	smthName("Smoother");

	LogMsg(VERB_NORMAL,"\n ");
	LogMsg(VERB_NORMAL,"[GEN] CONF_STRING' started!\n ");

	LogMsg(VERB_NORMAL,"[STR] Searching for string data file string.dat !");

	FILE *stringFile = nullptr;
	std::vector<double> xx,yy,zz;
	std::vector<int> endpoints;

	std::vector<double> xs, ys, zs;
	std::vector<int>   eps;

	if (((stringFile = fopen("./string.dat", "r")) == nullptr)) {
    	LogMsg(VERB_NORMAL, "[STR] none found !");
	}
	else {
    	LogMsg(VERB_NORMAL, "[STR] Found ! ");
    	int ii = 0;
    	double xa, ya, za;
    	bool ep;
    	char line[256]; // Assuming a maximum line length of 256 characters

			LogMsg(VERB_NORMAL, "[STR] Reading string.dat! ");
    	while (fgets(line, sizeof(line), stringFile) != nullptr) {
        	// Check if the line starts with '#' (header line)
        	if (line[0] == '#') {
            	continue; // Skip header lines
        	}

        	// Process data if it's not a header line
        	sscanf(line, "%lf %lf %lf %d", &xa, &ya, &za, &ep);
        	LogMsg(VERB_PARANOID, " x,y,z %.6f %.6f %.6f ep %d", xa, ya, za, ep);
        	xx.push_back(xa);
        	yy.push_back(ya);
        	zz.push_back(za);
        	endpoints.push_back(ep);
        	ii++;
    	}

    	fclose(stringFile); // Don't forget to close the file when done
			LogMsg(VERB_NORMAL, "[STR] We check loop closings #poins %d",xx.size());

			double x0 = xx[0],y0 = yy[0],z0=zz[0];
			double xi,yi,zi;
			int loop_number=1;

			LogMsg(VERB_HIGH, "[STR] loop %d ",loop_number);
			for(size_t i=0; i<xx.size();i++){

				if (endpoints[i]==0)
					continue;

				xi = xx[i];
				yi = yy[i];
				zi = zz[i];

				if (xi==x0 && yi==y0 &&zi==z0)
					continue;

				LogMsg(VERB_HIGH, "[STR] loop closing does not match beggining, patch! ");
				LogMsg(VERB_HIGH, "[STR] (%lf,%lf,%lf) (%lf,%lf,%lf)",x0,y0,z0,xi,yi,zi);

				xx.insert(xx.begin() + i+1, x0);
				yy.insert(yy.begin() + i+1, y0);
				zz.insert(zz.begin() + i+1, z0);
				endpoints.insert(endpoints.begin() + i+1, 1);
				endpoints[i] = 0; // it wasn't a proper ending

				if (xx.size() > i+2)
				{
					loop_number++;
					LogMsg(VERB_HIGH, "[STR] loop %d ",loop_number);
					LogMsg(VERB_HIGH, "[STR] size check %d %d",xx.size(),i+1);
					x0 = xx[i+2];
					y0 = yy[i+2];
					z0 = zz[i+2];
				}

			}

		const int numCopiesX = ic.kMax; // Number of copies to add
		const int numCopiesY = ic.kMax; // Number of copies to add
		const int numCopiesZ = ic.kMax; // Number of copies to add

		LogFlush();

		/* If explicit perdiodic copies are desired:
		- uncomment this
		- disable the dipoles in  anystringConf
		- pass xs,ys,zs  to anystringConf */

		// buildPeriodicLoopImages(xx, yy, zz, endpoints,
		//                         numCopiesX, numCopiesY, numCopiesZ,
		//                         axionField->Length(), axionField->Length(), axionField->TotalDepth(),
		//                         xs, ys, zs, eps);

	}

	prof.start();
	anystringConf (axionField, ic, xx.data(), yy.data(), zz.data(), xx.size(), endpoints.data(), endpoints.size());
	prof.stop();

	/* TODO wrong flops */
	prof.add("anystringConf", 0., xx.size()*axionField->Size()*axionField->DataSize()*1e-9);

	if (ic.siter>0)
	{
		prof.start();
		smoothXeon (axionField, ic.siter, ic.alpha);
		prof.stop();
		prof.add(smthName, 18.e-9*axionField->Size()*ic.siter, 8.e-9*axionField->Size()*axionField->DataSize()*ic.siter);
	}

	normaliseField(axionField, FIELD_M);

	axionField->setFolded(false);

	if (myCosmos->ICData().normcore){
		normCoreField	(axionField);
		relaxrho2(axionField);

		// Set velocity to zero after relaxing!
		scaleField(axionField, FIELD_V, 0.0);
	}

	if (!myCosmos->Mink()){ /* In Minkowski this is trivial */
		double R  = *axionField->RV();
		double Rp = myCosmos->Rp(*axionField->zV());
		axby(FIELD_M,FIELD_V,Rp*R,R);
		}
	if ( !(ic.kickalpha == 0.0) )
		scaleField (axionField, FIELD_V, 1.0+ic.kickalpha);

	if (!myCosmos->Mink()) /* In Minkowski this is trivial */
		scaleField (axionField, FIELD_M, *axionField->RV());



	LogMsg(VERB_NORMAL,"[GEN] CONF_STRING2 ended'' ");
}


// void	ConfGenerator::confapr(Cosmos *myCosmos, Scalar *axionField)
// {
// 		std::complex<float> *ma = static_cast<std::complex<float>*>(axionField->mStart());
// 		std::complex<float> *va = static_cast<std::complex<float>*> (axionField->vCpu());
// 		std::complex<float> *m2 = static_cast<std::complex<float>*> (axionField->m2Cpu());
//
// 	IcData ic = myCosmos->ICData();
//
// 	LogMsg(VERB_NORMAL,"\n ");
// 	LogMsg(VERB_NORMAL,"[GEN] CONF_APR started! adds two initial condition functions smooth + smooth or smooth + spax\n ");
//
// }




void	ConfGenerator::putxi(double xit, bool kspace)
{
	/* Builds a configuration with a given value of xit */
	LogMsg(VERB_NORMAL,"[GENputxi] putxi xi = %f, mode %d ",xit,kspace);
	/*This is the expression that follows from the definition of xi*/
	double nN3 = (6.0*xit*axionField->Delta()*axionField->Delta()/pow(*axionField->zV(),2));
	nN3 = min(nN3,1.0);

	if (kspace)
	{	AxionFFT::initPlan (axionField, FFT_CtoC_MtoM,  FFT_FWDBCK, "Initputxi");
		auto &myPlan = AxionFFT::fetchPlan("Initputxi");  // now transposed

		/* This is the phenomenological calibrated fit with MOM_MEXP2*/
		double nc = axionField->Length()*std::sqrt((nN3/4.7)*pow(1.-pow(nN3,1.5),-1./1.5));

		LogMsg(VERB_NORMAL,"[GENputxi] xit(logi)= %f estimated nN3 = %f -> n_critical = %f!",xit, nN3, nc);

		LogMsg(VERB_NORMAL,"[GENputxi] momConf with axionField->Length() %d kMax %d kcr %f! momConf %d\n ",axionField->Length(),axionField->Length(),nc,MOM_MEXP2);

		MomParms mopa;
			mopa.kMax = axionField->Length();
			mopa.kCrt = nc;
			mopa.mocoty = MOM_MEXP2;
			mopa.cmplx = true;
			mopa.mp = axionField->mStart();
		momConf(axionField, mopa);

		axionField->setFolded(false);

		myPlan.run(FFT_BCK);
	} else {
	/* This is the phenomenological calibrated fit with alpha =0.143*/
		int niter = (int) (0.8/nN3);

		LogMsg(VERB_NORMAL,"[GENputxi-smooth] xit(logi)= %f estimated nN3 = %f -> niter = %f!",xit, nN3, niter);

		IcData ic = axionField->BckGnd()->ICData();
		ic.fieldindex = FIELD_M;
		randConf (axionField,ic);

		if (niter>100) {
				LogMsg(VERB_NORMAL,"[GENputxi] WARNING!! More than 100 iterations is not particularly efficient! update VILGOR algorithm to use FFTs!!\n");
		}
		smoothXeon (axionField, niter, 0.143);
		axionField->setFolded(false);
	}
} //end putxi




double	ConfGenerator::anymean(FieldIndex ftipo)
{
	/* Computes the average value of rho for normalisation purposes */
	LogMsg(VERB_NORMAL,"[GEN] any mean %d ",ftipo);
	void* meandro ;
	double mean, Mean;

	switch(ftipo){
		case FIELD_M:
			meandro = static_cast<void *>(axionField->mStart());
		break;
		case FIELD_V:
			meandro = static_cast<void *>(axionField->vCpu());
		break;
		case FIELD_M2:
			meandro = static_cast<void *>(axionField->m2Cpu());
		break;
	}

	switch(axionField->Precision()){
		case FIELD_DOUBLE:{
			complex<double> *m = static_cast<complex<double>*>(meandro);
			#pragma omp parallel default(shared)
			{
				#pragma omp for schedule(static) reduction(+:mean)
				for (size_t idx = 0; idx < axionField->Size(); idx++)
				mean += abs(m[idx]);
			}
		} break;
		case FIELD_SINGLE:{
			complex<float> *m = static_cast<complex<float>*>(meandro);
			#pragma omp parallel
			{
				#pragma omp for schedule(static) reduction(+:mean)
				for (size_t idx = 0; idx < axionField->Size(); idx++)
				mean += (double) abs(m[idx]);
			}
		} break;
		}

	MPI_Allreduce(&mean, &Mean, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	LogMsg(VERB_NORMAL,"[GEN] mean %.10e ",Mean/((double) axionField->eSize()));
	return Mean/((double) axionField->eSize());
} //end rhomean




void	ConfGenerator::susum(FieldIndex ftipo1,FieldIndex ftipo2)
{
	/* Sum something 1 into something 2*/
	LogMsg(VERB_NORMAL,"[GEN] sum field%d into field$d ",ftipo1,ftipo2);
	void* meandro ;
	void* meandro2 ;

	switch(ftipo1){
		case FIELD_M:
			meandro = static_cast<void *>(axionField->mStart());
		break;
		case FIELD_V:
			meandro = static_cast<void *>(axionField->vCpu());
		break;
		case FIELD_M2:
			meandro = static_cast<void *>(axionField->m2Cpu());
		break;
	}
	switch(ftipo2){
		case FIELD_M:
			meandro2 = static_cast<void *>(axionField->mStart());
		break;
		case FIELD_V:
			meandro2 = static_cast<void *>(axionField->vCpu());
		break;
		case FIELD_M2:
			meandro2 = static_cast<void *>(axionField->m2Cpu());
		break;
	}

	switch(axionField->Precision()){
		case FIELD_DOUBLE:{
			complex<double> *m = static_cast<complex<double>*>(meandro);
			complex<double> *d = static_cast<complex<double>*>(meandro2);
			#pragma omp parallel default(shared)
			{
				#pragma omp for schedule(static)
				for (size_t idx = 0; idx < axionField->Size(); idx++)
				d[idx] += m[idx];
			}
		} break;
		case FIELD_SINGLE:{
			complex<float> *m = static_cast<complex<float>*>(meandro);
			complex<float> *d = static_cast<complex<float>*>(meandro2);
			#pragma omp parallel
			{
				#pragma omp for schedule(static)
				for (size_t idx = 0; idx < axionField->Size(); idx++)
				d[idx] += m[idx];
			}
		} break;
		}

	return;
} //end susum




void	ConfGenerator::mulmul(FieldIndex ftipo1,FieldIndex ftipo2)
{
	/* Multiplies something 1 into something 2*/
	LogMsg(VERB_NORMAL,"[GEN] multiply field%d times field%d ",ftipo2,ftipo1);
	void* meandro ;
	void* meandro2 ;

	switch(ftipo1){
		case FIELD_M:
			meandro = static_cast<void *>(axionField->mStart());
		break;
		case FIELD_V:
			meandro = static_cast<void *>(axionField->vCpu());
		break;
		case FIELD_M2:
			meandro = static_cast<void *>(axionField->m2Cpu());
		break;
	}
	switch(ftipo2){
		case FIELD_M:
			meandro2 = static_cast<void *>(axionField->mStart());
		break;
		case FIELD_V:
			meandro2 = static_cast<void *>(axionField->vCpu());
		break;
		case FIELD_M2:
			meandro2 = static_cast<void *>(axionField->m2Cpu());
		break;
	}

	switch(axionField->Precision()){
		case FIELD_DOUBLE:{
			complex<double> *m = static_cast<complex<double>*>(meandro);
			complex<double> *d = static_cast<complex<double>*>(meandro2);
			#pragma omp parallel default(shared)
			{
				#pragma omp for schedule(static)
				for (size_t idx = 0; idx < axionField->Size(); idx++)
				d[idx] *= m[idx];
			}
		} break;
		case FIELD_SINGLE:{
			complex<float> *m = static_cast<complex<float>*>(meandro);
			complex<float> *d = static_cast<complex<float>*>(meandro2);
			#pragma omp parallel
			{
				#pragma omp for schedule(static)
				for (size_t idx = 0; idx < axionField->Size(); idx++)
				d[idx] *= m[idx];
			}
		} break;
		}

	return;
} //end mulmul

void	ConfGenerator::axby(FieldIndex ftipo1, FieldIndex ftipo2, double a, double b)
{
	/* Multiplies something 1 into something 2*/
	LogMsg(VERB_NORMAL,"[GEN] axby (f%d) = (f%d)x%.e + (f%d)x%.e",ftipo2,ftipo2,b,ftipo1,a);
	void* meandro ;
	void* meandro2 ;

	switch(ftipo1){
		case FIELD_M:
			meandro = static_cast<void *>(axionField->mStart());
		break;
		case FIELD_V:
			meandro = static_cast<void *>(axionField->vCpu());
		break;
		case FIELD_M2:
			meandro = static_cast<void *>(axionField->m2Cpu());
		break;
	}
	switch(ftipo2){
		case FIELD_M:
			meandro2 = static_cast<void *>(axionField->mStart());
		break;
		case FIELD_V:
			meandro2 = static_cast<void *>(axionField->vCpu());
		break;
		case FIELD_M2:
			meandro2 = static_cast<void *>(axionField->m2Cpu());
		break;
	}

	switch(axionField->Precision()){
		case FIELD_DOUBLE:{
			complex<double> *m = static_cast<complex<double>*>(meandro);
			complex<double> *d = static_cast<complex<double>*>(meandro2);
			#pragma omp parallel default(shared)
			{
				#pragma omp for schedule(static)
				for (size_t idx = 0; idx < axionField->Size(); idx++)
				d[idx] = b*d[idx] + a*m[idx];
			}
		} break;
		case FIELD_SINGLE:{
			complex<float> *m = static_cast<complex<float>*>(meandro);
			complex<float> *d = static_cast<complex<float>*>(meandro2);
			#pragma omp parallel
			{
				#pragma omp for schedule(static)
				for (size_t idx = 0; idx < axionField->Size(); idx++)
				d[idx] = ((float) b)*d[idx] + ((float) a)*m[idx];
			}
		} break;
		}

	return;
} //end mulmul

void	genConf	(Cosmos *myCosmos, Scalar *field)
{
	LogMsg  (VERB_NORMAL, "[GEN] Called configurator generator II");
	LogFlush();

	auto	cGen = std::make_unique<ConfGenerator> (myCosmos, field);
	const bool kmLinearOnly = myCosmos->ICData().cType == CONF_KM
	                       && myCosmos->ICData().linmodevol
	                       && !myCosmos->ICData().kmFromLinearModes;

	switch (field->Device())
	{
		case DEV_CPU:
			cGen->runCpu ();
			if (!kmLinearOnly)
				field->exchangeGhosts(FIELD_M);
			break;

		case DEV_GPU:
			// cGen->runGpu ();
			// field->exchangeGhosts(FIELD_M);
			field->setDev(DEV_CPU);
			cGen->runCpu ();
			field->setDev(DEV_GPU);
			if (!kmLinearOnly)
			{
				field->transferDev(FIELD_MV);
				field->transferGravityDev();
			}
			break;

		default:
			LogError ("Not a valid device");
			break;
	}

	return;
}
