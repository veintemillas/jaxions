#ifndef	_PROPCLASS_
	#define	_PROPCLASS_

	#include <cmath>
	#include <string>
	#include <cstring>
	#include <functional>
	#include "propagator/propBase.h"
	#include "scalar/scalarField.h"
	#include "scalar/fourier.h"
	#include "utils/utils.h"


	#ifdef USE_2DCYL
	#include "propagator/propXeon_2Dcyl.h"
	#else
	#include "propagator/propXeon.h"
	#endif

	#include "propagator/propThetaXeon.h"
	#include "propagator/propPaxionMode.h"
#ifdef USE_GRAV
	#include "propagator/propThetaGravityXeon.h"
	#include "propagator/propPaxionGravityXeon.h"
#endif
	#include "propagator/laplacian.h"
	#include "propagator/sPropXeon.h"
	#include "propagator/fsPropXeon.h"
	#include "propagator/fsPropThetaXeon.h"
	#include "propagator/sPropThetaXeon.h"
	#include "propagator/propNaxXeon.h"
	#include "propagator/propPaxXeon.h"
	#include "gravity/potential.h"

	#ifdef	USE_GPU
		#include <cuda.h>
		#include <cuda_runtime.h>
		#include <cuda_device_runtime_api.h>
		#include "propagator/propGpu.h"
		#include "propagator/propThetaGpu.h"
		#include "propagator/propThetaModeGpu.h"
		#include "propagator/propPaxGpu.h"
	#endif

	#ifdef	__GNUG__
		#pragma GCC optimize ("unroll-loops")
	#endif

	void loadparms(PropParms *pipar, Scalar *field);

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	class	PropClass : public PropBase
	{
		protected:

		Scalar		*axion;
		const size_t	Lx, Lz, V, S;
		const double	ood2;
		double		&lambda;
		FieldPrecision	precision;
		double		&gamma;
		LambdaType	lType;

		double	c[nStages + (lastStage == PROP_LAST  ? 1 : 0)];
		double	d[nStages + (lastStage == PROP_FIRST ? 1 : 0)];

		public:

		inline	 PropClass(Scalar *field, const PropcType spec);
		inline	~PropClass() override {};

		inline void	setCoeff(const double * __restrict__ nC, const double * __restrict__ nD) {
			for(int i=0; i<nStages; i++) { c[i] = nC[i]; d[i] = nD[i]; } if (lastStage == PROP_FIRST) { d[nStages] = nD[nStages]; } if (lastStage == PROP_LAST) { c[nStages] = nC[nStages]; }
		}


		inline void	sRunCpu	(const double)	override;	// Saxion propagator
		inline void	sRunGpu	(const double)	override;
		inline void	sSpecCpu(const double)	override;	// Saxion spectral propagator
		inline void	sFpecCpu(const double)	override;	// Saxion spectral propagator


		inline void	tRunCpu	(const double)	override;	// Axion propagator
#ifdef USE_GRAV
		inline void	tGravRunCpu(const double);		// Coupled theta + Phi CPU propagator
#endif
		inline void	tRunGpu	(const double)	override;
		inline void	tSpecCpu(const double)	override;	// Axion spectral propagator
		inline void	tFpecCpu(const double)	override;	// Axion spectral propagator exeriment

		inline void	tModeRunCpu	(const double)	override;	// Axion linear Mode propagator
#ifdef USE_GPU
		inline void	tModeRunGpu	(const double);	             // Axion linear modes, GPU
#endif
		inline void	pModeRunCpu	(const double);             // Paxion linear modes
#ifdef USE_GPU
		inline void	pModeRunGpu	(const double);             // Paxion linear modes, GPU
#endif

		inline void	nRunCpu	(const double)	override;			// Naxion propagator

		inline void	pRunCpu	(const double)	override;			// Paxion propagator
		inline void	pRunGpu	(const double)	override;			// Paxion propagator
#ifdef USE_GRAV
		inline void pGravRunCpu(const double);                 // Paxion + external Phi
		inline void pGravRunGpu(const double);                 // Paxion + external Phi
#endif

		inline void	lowCpu	(const double)	override;	// Lowmem only available for saxion non-spectral
		inline void	lowGpu	(const double)	override;
		inline void tlowGpu  (const double)  override;      // Lowmem GPU theta useful for serverGPUs
#ifdef USE_GRAV
		inline void tGravLowGpu(const double);              // Coupled theta + Phi lowmem GPU
#endif

		inline double	cFlops	(const PropcType)	override;
		inline double	cBytes	(const PropcType)	override;

	};

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
		PropClass<nStages, lastStage, VQcd>::PropClass(Scalar *field, PropcType spec) : axion(field), Lx(field->Length()), Lz(field->eDepth()), V(field->Size()), S(field->Surf()),
		ood2(1./(field->Delta()*field->Delta())), lambda(field->BckGnd()->Lambda()), precision(field->Precision()), gamma(field->BckGnd()->Gamma()), lType(field->LambdaT()) {

		/*	Default block size gives just one block	*/
		int tmp   = field->DataAlign()/field->DataSize();
		int shift = 0;

		while (tmp != 1) {
			shift++;
			tmp >>= 1;
		}

		xBest = xBlock = Lx << shift;
		yBest = yBlock = Lx >> shift;
		zBest = zBlock = Lz;

		gravity = false;

#ifdef USE_GRAV
		/* Linear radial modes do not own 3D gravity fields.  Spatial gravity
		 * supports theta and the WKB paxion amplitude; other field types remain
		 * deliberately unavailable in a USE_GRAV build. */
		const bool thetaGravity = field->Field() == FIELD_AXION
		                       || field->Field() == FIELD_AXION_MOD;
		const bool paxionGravity = field->Field() == FIELD_PAXION;
		const bool supportedGravity = spec == PROPC_BASE &&
			((thetaGravity && (field->Device() == DEV_CPU ||
			  (field->Device() == DEV_GPU && (field->LowMemGPU() || field->LowMem()))))
			 || (paxionGravity && (field->Device() == DEV_CPU || field->Device() == DEV_GPU)));
		if (spec != PROP_MODES && !supportedGravity) {
			LogError("USE_GRAV supports spatial theta and paxion propagators only");
			exit(1);
		}
#endif

		switch (spec){
			case PROPC_SPEC:
				switch (field->Device()) {
					case	DEV_CPU:
						if (field->LowMem()) {
							LogError ("Error: Lowmem not supported with spectral propagators");
							exit(1);
						}

						propSaxion = [this](const double dz) { this->sSpecCpu(dz); };
						propAxion  = [this](const double dz) { this->tSpecCpu(dz); };
						break;

					case	DEV_GPU:
					LogMsg	(VERB_HIGH, "Warning: spectral propagators not supported in gpus, Exit");
					exit(1);
					break;

					default:
						LogError ("Error: not a valid device");
						return;
					}
					break;

			case PROPC_FSPEC:
				switch (field->Device()) {
					case	DEV_CPU:
						if (field->LowMem()) {
							LogError ("Error: Lowmem not supported with fpectral propagators");
							exit(1);
						}

						propSaxion = [this](const double dz) { this->sFpecCpu(dz); };
						propAxion  = [this](const double dz) { this->tFpecCpu(dz); }; // preliminar
						break;

						case	DEV_GPU:
						LogMsg	(VERB_HIGH, "Warning: spectral propagators not supported in gpus, Exit");
						exit(1);
						break;

					default:
						LogError ("Error: not a valid device");
						return;
					}
					break;

			case PROP_MODES:
				if (field->PaxionMode())
#ifdef USE_GPU
				{
					if (field->Device() == DEV_GPU)
						propAxion = [this](const double dz) { this->pModeRunGpu(dz); };
					else
						propAxion = [this](const double dz) { this->pModeRunCpu(dz); };
				}
#else
					propAxion = [this](const double dz) { this->pModeRunCpu(dz); };
#endif
				else
#ifdef USE_GPU
				{
					if (field->Device() == DEV_GPU)
					{
						LogMsg(VERB_NORMAL,"[KM] Linear theta modes: GPU");
						propAxion = [this](const double dz) { this->tModeRunGpu(dz); };
					}
					else
						propAxion = [this](const double dz) { this->tModeRunCpu(dz); };
				}
#else
					propAxion = [this](const double dz) { this->tModeRunCpu(dz); };
#endif
			break;
			default:
			case PROPC_BASE:
				switch (field->Device()) {
					case	DEV_CPU:
						if (field->LowMem()) {
							propSaxion = [this](const double dz) { this->lowCpu(dz); };
#ifdef USE_GRAV
							propAxion  = [this](const double dz) { this->tGravRunCpu(dz); };
							propPaxion = [this](const double dz) { this->pGravRunCpu(dz); };
#else
							propAxion  = [this](const double dz) { this->tRunCpu(dz); };
#endif
						} else {
							propSaxion = [this](const double dz) { this->sRunCpu(dz); };
#ifdef USE_GRAV
							propAxion  = [this](const double dz) { this->tGravRunCpu(dz); };
#else
							propAxion  = [this](const double dz) { this->tRunCpu(dz); };
#endif
							propNaxion = [this](const double dz) { this->nRunCpu(dz); };
#ifdef USE_GRAV
							propPaxion = [this](const double dz) { this->pGravRunCpu(dz); };
#else
							propPaxion = [this](const double dz) { this->pRunCpu(dz); };
#endif
						}
						break;

					case	DEV_GPU:
						if (field->LowMemGPU() || field->LowMem()) {
							propSaxion = [this](const double dz) { this->lowGpu(dz); };
#ifdef USE_GRAV
							propAxion  = [this](const double dz) { this->tGravLowGpu(dz); };
#else
							propAxion  = [this](const double dz) { this->tlowGpu(dz); };
#endif
#ifdef USE_GRAV
							propPaxion = [this](const double dz) { this->pGravRunGpu(dz); };
#else
							propPaxion = [this](const double dz) { this->pRunGpu(dz); };
#endif
						} else {
							propSaxion = [this](const double dz) { this->sRunGpu(dz); };
							propAxion  = [this](const double dz) { this->tRunGpu(dz); };
#ifdef USE_GRAV
							propPaxion = [this](const double dz) { this->pGravRunGpu(dz); };
#else
							propPaxion = [this](const double dz) { this->pRunGpu(dz); };
#endif
						}
						break;

					default:
						LogError ("Error: not a valid device");
						return;
				}
				break;
		}

	}

	/*		GPU PROPAGATORS			*/

	// Generic axion propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::tRunGpu	(const double dz) {
	#ifdef  USE_GPU
		PropParms ppar;
		loadparms(&ppar, axion);
		const uint uLx = Lx, uLz = Lz, uS = ppar.Ng*S, uV = V;
		const uint ext = uV + uS;

		double *z  = axion->zV();

		double *cD = d;

		const bool wMod = (axion->Field() == FIELD_AXION_MOD) ? true : false;

		if (lastStage == PROP_FIRST) {
			const double	d0 = d[0];

			updateMGpu(axion->mGpu(), axion->vGpu(), ppar, dz, d0, uS, ext, precision, xBlock, yBlock, zBlock, ((cudaStream_t *)axion->Streams())[2], FIELD_AXION);
			*z += dz*d0;
			axion->updateR();
			cD = &(d[1]);
			cudaDeviceSynchronize();	// This is not strictly necessary, but simplifies things a lot
		}

		#pragma unroll
		for (int s = 0; s<nStages; s+=2) {

			loadparms(&ppar, axion);

			const double	c1 = c[s], c2 = c[s+1], d1 = cD[s], d2 = cD[s+1];

			propThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c1, d1, 2*uS, uV, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[2], wMod);
			axion->exchangeGhosts(FIELD_M);
			propThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c1, d1, uS, 2*uS, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[0], wMod);
			propThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c1, d1, uV,  ext, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[1], wMod);
			cudaDeviceSynchronize();        // This is not strictly necessary, but simplifies things a lot

			*z += dz*d1;
			axion->updateR();
			loadparms(&ppar, axion);

			propThetaGpu(axion->m2Gpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c2, d2, 2*uS, uV, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[2], wMod);
			axion->exchangeGhosts(FIELD_M2);
			propThetaGpu(axion->m2Gpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c2, d2, uS, 2*uS, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[0], wMod);
			propThetaGpu(axion->m2Gpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c2, d2, uV,  ext, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[1], wMod);
			cudaDeviceSynchronize();        // This is not strictly necessary, but simplifies things a lot
			*z += dz*d2;
			axion->updateR();
		}

		if (lastStage == PROP_LAST) {
			LogMsg (VERB_HIGH, "Warning: axion propagator not optimized yet for odd propagators, performance might be reduced");

			const double	c0 = c[nStages];

			loadparms(&ppar, axion);

			propThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c0, 0., 2*uS, uV, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[2], wMod);
			axion->exchangeGhosts(FIELD_M);
			propThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c0, 0., uS, 2*uS, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[0], wMod);
			propThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c0, 0., uV,  ext, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[1], wMod);
			cudaDeviceSynchronize();        // This is not strictly necessary, but simplifies things a lot
		}
	#else
		LogError ("Error: gpu support not built");
		exit(1);
	#endif
	}

	// Generic saxion propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::sRunGpu	(const double dz) {
	#ifdef	USE_GPU

		PropParms ppar;
		loadparms(&ppar, axion);

		const uint uLx = Lx, uLz = Lz, uS = ppar.Ng*S, uV = V;
		const uint ext = uV + uS;

		double *z = axion->zV();
		auto *cD = d;

		if (lastStage == PROP_FIRST) {
			const double	d0 = d[0];

			updateMGpu(axion->mGpu(), axion->vGpu(), ppar, dz, d0, uS, ext, precision, xBlock, yBlock, zBlock, ((cudaStream_t *)axion->Streams())[2]);
			*z += dz*d0;
			axion->updateR();
			cD = &(d[1]);
			cudaDeviceSynchronize();	// This is not strictly necessary, but simplifies things a lot
		}

		#pragma unroll
		for (int s = 0; s<nStages; s+=2) {

			loadparms(&ppar, axion);

			const double	c1 = c[s], c2 = c[s+1], d1 = cD[s], d2 = cD[s+1];

			propagateGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c1, d1, 2*uS, uV, VQcd, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[2]);
			axion->exchangeGhosts(FIELD_M);
			propagateGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c1, d1, uS, 2*uS, VQcd, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[0]);
			if (uV>uS)
			propagateGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c1, d1, uV,  ext, VQcd, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[1]);

			cudaDeviceSynchronize();	// This is not strictly necessary, but simplifies things a lot

			*z += dz*d1;
			axion->updateR();
			loadparms(&ppar, axion);

			propagateGpu(axion->m2Gpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c2, d2, 2*uS, uV, VQcd, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[2]);
			axion->exchangeGhosts(FIELD_M2);
			propagateGpu(axion->m2Gpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c2, d2, uS, 2*uS, VQcd, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[0]);
			if (uV>uS)
			propagateGpu(axion->m2Gpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c2, d2, uV,  ext, VQcd, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[1]);

			cudaDeviceSynchronize();	// This is not strictly necessary, but simplifies things a lot
			*z += dz*d2;
			axion->updateR();
		}

		if (lastStage == PROP_LAST) {
			const double    c0 = c[nStages];

			loadparms(&ppar, axion);

			propagateGpu(axion->mGpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c0, 0.0, uS*2, uV, VQcd, precision, xBlock, yBlock, zBlock,
				  ((cudaStream_t *)axion->Streams())[2]);
			axion->exchangeGhosts(FIELD_M);
			propagateGpu(axion->mGpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c0, 0.0, uS, uS*2, VQcd, precision, xBlock, yBlock, zBlock,
				  ((cudaStream_t *)axion->Streams())[0]);
			if (uV>uS)
			propagateGpu(axion->mGpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c0, 0.0, uV,  ext, VQcd, precision, xBlock, yBlock, zBlock,
				  ((cudaStream_t *)axion->Streams())[1]);
		}

	#else
		LogError ("Error: gpu support not built");
		exit(1);
	#endif
	}

	// Generic axion lowmem propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::tlowGpu	(const double dz) {
	#ifdef  USE_GPU
		LogMsg(VERB_PARANOID,"[prop] axion loe mem");
		PropParms ppar;
		loadparms(&ppar, axion);
		const uint uLx = Lx, uLz = Lz, uS = ppar.Ng*S, uV = V;
		const uint ext = uV + uS;

		double *z  = axion->zV();

		double *cD = d;

		const bool wMod = (axion->Field() == FIELD_AXION_MOD) ? true : false;

		if (lastStage == PROP_FIRST) {
			const double	d0 = d[0];
			LogMsg(VERB_PARANOID,"[prop] axion loe mem 11");

			updateMThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, 0., d0, uS, ext, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[2], wMod);
			*z += dz*d0;
			axion->updateR();
			cD = &(d[1]);
			cudaDeviceSynchronize();	// This is not strictly necessary, but simplifies things a lot
		}

		#pragma unroll
		for (int s = 0; s<nStages; s++) {
			LogMsg(VERB_PARANOID,"[prop] axion loe mem s = %d cD %f",s, cD[s]);
			loadparms(&ppar, axion);

			const double	c1 = c[s], d1 = cD[s];

			updateVThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c1, d1, 2*uS, uV, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[2], wMod);
			axion->exchangeGhosts(FIELD_M);
			updateVThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c1, d1, uS, 2*uS, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[0], wMod);
			updateVThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c1, d1, uV,  ext, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[1], wMod);
			cudaStreamSynchronize(((cudaStream_t *)axion->Streams())[0]);
			cudaStreamSynchronize(((cudaStream_t *)axion->Streams())[1]);
			//cudaDeviceSynchronize();
			updateMThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c1, d1, uS, ext, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[2], wMod);

			//cudaDeviceSynchronize();        // This is not strictly necessary, but simplifies things a lot

			*z += dz*d1;
			axion->updateR();
			cudaStreamSynchronize(((cudaStream_t *)axion->Streams())[2]);
		}

		if (lastStage == PROP_LAST) {
			const double	c0 = c[nStages];

			loadparms(&ppar, axion);

			updateVThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c0, 0., 2*uS, uV, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[2], wMod);
			axion->exchangeGhosts(FIELD_M);
			updateVThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c0, 0., uS, 2*uS, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[0], wMod);
			updateVThetaGpu(axion->mGpu(), axion->vGpu(), axion->m2Gpu(), ppar, dz, c0, 0., uV,  ext, precision, xBlock, yBlock, zBlock,
				    ((cudaStream_t *)axion->Streams())[1], wMod);
			cudaDeviceSynchronize();        // This is not strictly necessary, but simplifies things a lot
		}
	#else
		LogError ("Error: gpu support not built");
		exit(1);
	#endif
	}

#ifdef USE_GRAV
	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void PropClass<nStages, lastStage, VQcd>::tGravLowGpu(const double dz) {
#ifdef USE_GPU
		PropParms ppar;
		loadparms(&ppar, axion);
		const uint uS = ppar.Ng*S, uV = V, ext = uV+uS;
		double *z = axion->zV();
		double *cD = d;
		const bool wMod = axion->Field() == FIELD_AXION_MOD;
		auto kick = [&](const uint begin, const uint end, const double coefficient,
		                cudaStream_t &stream) {
			if (axion->Conformal())
				updateVThetaGravityGpu(axion->mGpu(), axion->vGpu(),
					axion->gravGpu(), axion->gravPGpu(), ppar, dz, coefficient,
					begin, end, precision, stream, wMod);
			else
				updateVThetaAngularGravityGpu(axion->mGpu(), axion->vGpu(),
					axion->gravGpu(), axion->gravPGpu(), ppar, dz, coefficient,
					begin, end, precision, stream, wMod, axion->ThetaShift());
		};

		if (lastStage == PROP_FIRST) {
			const double d0 = d[0];
			updateMThetaGravityGpu(axion->mGpu(), axion->vGpu(),
				axion->gravGpu(), axion->gravPGpu(), ppar, dz, d0,
				uS, ext, precision, ((cudaStream_t *)axion->Streams())[2]);
			*z += dz*d0;
			axion->updateR();
			cD = &(d[1]);
			cudaDeviceSynchronize();
		}

		#pragma unroll
		for (int s=0; s<nStages; ++s) {
			loadparms(&ppar, axion);
			const double c1 = c[s], d1 = cD[s];
			kick(2*uS, uV, c1, ((cudaStream_t *)axion->Streams())[2]);
			axion->exchangeGhosts(FIELD_M);
			axion->exchangeGravityGhosts(false);
			kick(uS, 2*uS, c1, ((cudaStream_t *)axion->Streams())[0]);
			kick(uV, ext, c1, ((cudaStream_t *)axion->Streams())[1]);
			cudaStreamSynchronize(((cudaStream_t *)axion->Streams())[0]);
			cudaStreamSynchronize(((cudaStream_t *)axion->Streams())[1]);
			updateMThetaGravityGpu(axion->mGpu(), axion->vGpu(),
				axion->gravGpu(), axion->gravPGpu(), ppar, dz, d1,
				uS, ext, precision, ((cudaStream_t *)axion->Streams())[2]);
			*z += dz*d1;
			axion->updateR();
			cudaStreamSynchronize(((cudaStream_t *)axion->Streams())[2]);
		}

		if (lastStage == PROP_LAST) {
			loadparms(&ppar, axion);
			const double c0 = c[nStages];
			kick(2*uS, uV, c0, ((cudaStream_t *)axion->Streams())[2]);
			axion->exchangeGhosts(FIELD_M);
			axion->exchangeGravityGhosts(false);
			kick(uS, 2*uS, c0, ((cudaStream_t *)axion->Streams())[0]);
			kick(uV, ext, c0, ((cudaStream_t *)axion->Streams())[1]);
			cudaDeviceSynchronize();
		}
#else
		LogError("Error: gpu support not built");
		exit(1);
#endif
	}
#endif


	// Generic saxion lowmem propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::lowGpu	(const double dz) {
	#ifdef	USE_GPU

		PropParms ppar;
		loadparms(&ppar, axion);

		const uint uLx = Lx, uLz = Lz, uS = ppar.Ng*S, uV = V;
		const uint ext = uV + uS;

		double *z = axion->zV();

		auto *cD = d;
		if (lastStage == PROP_FIRST) {
			const double	d0 = d[0];

			updateMGpu(axion->mGpu(), axion->vGpu(), ppar, dz, d0, uS, ext, precision, xBlock, yBlock, zBlock, ((cudaStream_t *)axion->Streams())[2]);
			*z += dz*d0;
			axion->updateR();
			cD = &(d[1]);
			cudaDeviceSynchronize();	// This is not strictly necessary, but simplifies things a lot
		}

		#pragma unroll
		for (int s = 0; s<nStages; s++) {

			loadparms(&ppar, axion);

			const double c0 = c[s], d0 = d[s];

			propagateGpu(axion->mGpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c0, 0.0, 2*uS, uV, VQcd, precision, xBlock, yBlock, zBlock,
				  ((cudaStream_t *)axion->Streams())[2]);
			axion->exchangeGhosts(FIELD_M);
			propagateGpu(axion->mGpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c0, 0.0, uS, 2*uS, VQcd, precision, xBlock, yBlock, zBlock,
				  ((cudaStream_t *)axion->Streams())[0]);
			propagateGpu(axion->mGpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c0, 0.0, uV,  ext, VQcd, precision, xBlock, yBlock, zBlock,
				  ((cudaStream_t *)axion->Streams())[1]);
			cudaStreamSynchronize(((cudaStream_t *)axion->Streams())[0]);
			cudaStreamSynchronize(((cudaStream_t *)axion->Streams())[1]);
			updateMGpu(axion->mGpu(), axion->vGpu(), ppar, dz, d0, uS, ext, precision, xBlock, yBlock, zBlock, ((cudaStream_t *)axion->Streams())[2]);

			cudaStreamSynchronize(((cudaStream_t *)axion->Streams())[2]);
			*z += dz*d0;
			axion->updateR();
		}

		if (lastStage == PROP_LAST) {
			const double c0 = c[nStages];

			loadparms(&ppar, axion);

			propagateGpu(axion->mGpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c0, 0.0, 2*uS, uV, VQcd, precision, xBlock, yBlock, zBlock,
				  ((cudaStream_t *)axion->Streams())[2]);
			axion->exchangeGhosts(FIELD_M);
			propagateGpu(axion->mGpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c0, 0.0, uS, 2*uS, VQcd, precision, xBlock, yBlock, zBlock,
				  ((cudaStream_t *)axion->Streams())[0]);
			propagateGpu(axion->mGpu(), axion->vGpu(), axion->mGpu(), ppar, dz, c0, 0.0, uV,  ext, VQcd, precision, xBlock, yBlock, zBlock,
				  ((cudaStream_t *)axion->Streams())[1]);
			cudaDeviceSynchronize();
		}
	#else
		LogError ("Error: gpu support not built");
		exit(1);
	#endif
	}


	// Generic GPU paxion propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::pRunGpu	(const double dz) {
	#ifdef  USE_GPU
		double *z  = axion->zV();
		PropParms ppar;
		loadparms(&ppar, axion);

		/* Returns ghost size region in slices */
		size_t BO = ppar.Ng*S;
		LogMsg(VERB_HIGH,"[propPaxGPU] dt %e Ng %d ood2 %e beta %f msa %f PC %f %f %f ",
			dz, ppar.Ng,ppar.ood2a,ppar.beta,ppar.msa,ppar.PC[0],ppar.PC[1],ppar.PC[2]);

		ppar.sign   = 1;
		ppar.grav   = axion->BckGnd()->ICData().grav; /*TODO*/

		/* No gravity in GPU yet */
		// if (gravity){
		// 	calculateGraviPotential	();
		// 	propagatePaxKernelXeon<KIDI_POT_GRAV>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, 0.5*dz, BO,   V+BO, precision, xBlock, yBlock, zBlock);
		// } else
			propagatePaxGPU<KIDI_POT>(axion->mGpu(), axion->vGpu(), ppar, 0.5*dz, BO,   V+BO, precision, xBlock, yBlock, zBlock,((cudaStream_t *)axion->Streams())[0]);
			cudaDeviceSynchronize(); 

		#pragma unroll
		for (int s = 0; s<nStages; s++) {

			const double	c1 = c[s], d1 = d[s];

			loadparms(&ppar, axion);
			ppar.sign   = 1;
			
			propagatePaxGPU<KIDI_LAP>(axion->mGpu(), axion->vGpu(), ppar, dz*c1, 2*BO, V   , precision, xBlock, yBlock, zBlock,((cudaStream_t *)axion->Streams())[2]);
			axion->exchangeGhosts(FIELD_M);
			propagatePaxGPU<KIDI_LAP>(axion->mGpu(), axion->vGpu(), ppar, dz*c1, BO  , 2*BO, precision, xBlock, yBlock, zBlock,((cudaStream_t *)axion->Streams())[0]);
			propagatePaxGPU<KIDI_LAP>(axion->mGpu(), axion->vGpu(), ppar, dz*c1, V   , V+BO, precision, xBlock, yBlock, zBlock,((cudaStream_t *)axion->Streams())[1]);
			cudaDeviceSynchronize();        // This is not strictly necessary, but simplifies things a lot

			loadparms(&ppar, axion);
			ppar.sign   = -1;

			propagatePaxGPU<KIDI_LAP>(axion->vGpu(), axion->mGpu(), ppar, dz*d1, 2*BO, V   , precision, xBlock, yBlock, zBlock,((cudaStream_t *)axion->Streams())[2]);
			axion->exchangeGhosts(FIELD_V);
			propagatePaxGPU<KIDI_LAP>(axion->vGpu(), axion->mGpu(), ppar, dz*d1, BO  , 2*BO, precision, xBlock, yBlock, zBlock,((cudaStream_t *)axion->Streams())[0]);
			propagatePaxGPU<KIDI_LAP>(axion->vGpu(), axion->mGpu(), ppar, dz*d1, V   , V+BO, precision, xBlock, yBlock, zBlock,((cudaStream_t *)axion->Streams())[1]);
			cudaDeviceSynchronize();        // This is not strictly necessary, but simplifies things a lot

			*z += dz*d1;
			axion->updateR();
			}		

			loadparms(&ppar, axion);
			ppar.sign   = 1;	
			propagatePaxGPU<KIDI_POT>(axion->mGpu(), axion->vGpu(), ppar, 0.5*dz, BO,   V+BO, precision, xBlock, yBlock, zBlock,((cudaStream_t *)axion->Streams())[0]);
			cudaDeviceSynchronize(); 
	#else
		LogError ("Error: gpu support not built");
		exit(1);
	#endif
	}

#ifdef USE_GRAV
	// WKB paxion in an externally evolved Newtonian potential (GPU).
	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void PropClass<nStages, lastStage, VQcd>::pGravRunGpu(const double dz) {
#ifdef USE_GPU
		PropParms ppar;
		loadparms(&ppar,axion);
		const size_t BO=ppar.Ng*S, begin=BO, end=V+BO;
		double *z=axion->zV();
		auto stream0=((cudaStream_t *)axion->Streams())[0];
		auto stream2=((cudaStream_t *)axion->Streams())[2];

		/* The nonlinear axion phase and m_a R Phi commute pointwise.  Applying
		 * each for a half step gives the same Strang endpoint structure as the
		 * ordinary paxion propagator. */
		ppar.sign=1;
		propagatePaxGPU<KIDI_POT>(axion->mGpu(),axion->vGpu(),ppar,0.5*dz,
			begin,end,precision,xBlock,yBlock,zBlock,stream0);
		rotatePaxionGravityGpu(axion->mGpu(),axion->vGpu(),axion->gravGpu(),
			ppar,0.5*dz,begin,end,precision,xBlock,yBlock,zBlock,stream0);
		cudaDeviceSynchronize();

		#pragma unroll
		for (int s=0;s<nStages;++s) {
			const double c1=c[s], d1=d[s];
			loadparms(&ppar,axion);

			axion->exchangeGravityGhosts(false);
			updatePaxionGravityMomentumGpu(axion->gravGpu(),axion->gravPGpu(),
				ppar,dz,c1,begin,end,precision,xBlock,yBlock,zBlock,stream2);

			ppar.sign=1;
			propagatePaxGPU<KIDI_LAP>(axion->mGpu(),axion->vGpu(),ppar,dz*c1,
				2*BO,V,precision,xBlock,yBlock,zBlock,stream2);
			axion->exchangeGhosts(FIELD_M);
			propagatePaxGPU<KIDI_LAP>(axion->mGpu(),axion->vGpu(),ppar,dz*c1,
				BO,2*BO,precision,xBlock,yBlock,zBlock,stream0);
			propagatePaxGPU<KIDI_LAP>(axion->mGpu(),axion->vGpu(),ppar,dz*c1,
				V,end,precision,xBlock,yBlock,zBlock,
				((cudaStream_t *)axion->Streams())[1]);
			cudaDeviceSynchronize();

			loadparms(&ppar,axion);
			ppar.sign=-1;
			propagatePaxGPU<KIDI_LAP>(axion->vGpu(),axion->mGpu(),ppar,dz*d1,
				2*BO,V,precision,xBlock,yBlock,zBlock,stream2);
			axion->exchangeGhosts(FIELD_V);
			propagatePaxGPU<KIDI_LAP>(axion->vGpu(),axion->mGpu(),ppar,dz*d1,
				BO,2*BO,precision,xBlock,yBlock,zBlock,stream0);
			propagatePaxGPU<KIDI_LAP>(axion->vGpu(),axion->mGpu(),ppar,dz*d1,
				V,end,precision,xBlock,yBlock,zBlock,
				((cudaStream_t *)axion->Streams())[1]);
			updatePaxionGravityFieldGpu(axion->gravGpu(),axion->gravPGpu(),ppar,
				dz,d1,begin,end,precision,xBlock,yBlock,zBlock,stream2);
			cudaDeviceSynchronize();
			*z += dz*d1;
			axion->updateR();
		}

		if (lastStage == PROP_LAST) {
			loadparms(&ppar,axion);
			const double c0=c[nStages];
			axion->exchangeGravityGhosts(false);
			updatePaxionGravityMomentumGpu(axion->gravGpu(),axion->gravPGpu(),
				ppar,dz,c0,begin,end,precision,xBlock,yBlock,zBlock,stream2);
			ppar.sign=1;
			propagatePaxGPU<KIDI_LAP>(axion->mGpu(),axion->vGpu(),ppar,dz*c0,
				begin,end,precision,xBlock,yBlock,zBlock,stream0);
			cudaDeviceSynchronize();
		}

		loadparms(&ppar,axion);
		ppar.sign=1;
		rotatePaxionGravityGpu(axion->mGpu(),axion->vGpu(),axion->gravGpu(),
			ppar,0.5*dz,begin,end,precision,xBlock,yBlock,zBlock,stream0);
		propagatePaxGPU<KIDI_POT>(axion->mGpu(),axion->vGpu(),ppar,0.5*dz,
			begin,end,precision,xBlock,yBlock,zBlock,stream0);
		cudaDeviceSynchronize();
#else
		LogError("Error: gpu support not built");
		exit(1);
#endif
	}
#endif


	/*		CPU PROPAGATORS			*/

	// Generic axion propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::tRunCpu	(const double dz) {
		double *z  = axion->zV();
		double *cD = d;
		double lme = axion->BckGnd()->ICData().linmodevol;
		const bool wMod = (axion->Field() == FIELD_AXION_MOD) ? true : false;

		PropParms ppar;
		loadparms(&ppar, axion);

		/* Returns ghost size region in slices */
		size_t BO = ppar.Ng*S;

		if (lastStage == PROP_FIRST) {
			/* Last kick */
			LogMsg (VERB_PARANOID, "Warning: axion propagator not optimized yet for odd propagators, performance might be reduced");
			const double	d0 = d[0];
			/* First drift no kick c = 0 */

			updateMThetaXeon(axion->mCpu(), axion->vCpu(), dz, d0, Lx, BO, V+BO, precision, xBlock, yBlock, zBlock);
			*z += dz*d0;
			axion->updateR();
			cD = &(d[1]);
		}

		#pragma unroll
		for (int s = 0; s<nStages; s+=2) {
			axion->sendGhosts(FIELD_M, COMM_SDRV);

			const double c1 = c[s], c2 = c[s+1], d1 = cD[s], d2 = cD[s+1];

			loadparms(&ppar, axion);

			propThetaKernelXeon(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c1, d1, 2*BO, V , precision, xBlock, yBlock, zBlock, wMod, VQcd);
			axion->sendGhosts(FIELD_M, COMM_WAIT);
			propThetaKernelXeon(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c1, d1, BO, 2*BO, precision, xBlock, yBlock, zBlock, wMod, VQcd);
			if (V>BO)
			propThetaKernelXeon(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c1, d1, V , V+BO, precision, xBlock, yBlock, zBlock, wMod, VQcd);
			*z += dz*d1;
			axion->updateR();
			axion->sendGhosts(FIELD_M2, COMM_SDRV);

			loadparms(&ppar, axion);

			propThetaKernelXeon(axion->m2Cpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c2, d2, 2*BO, V   , precision, xBlock, yBlock, zBlock, wMod, VQcd);
			axion->sendGhosts(FIELD_M2, COMM_WAIT);
			propThetaKernelXeon(axion->m2Cpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c2, d2, BO  , 2*BO, precision, xBlock, yBlock, zBlock, wMod, VQcd);
			if (V>BO)
			propThetaKernelXeon(axion->m2Cpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c2, d2, V   , V+BO, precision, xBlock, yBlock, zBlock, wMod, VQcd);
			*z += dz*d2;
			axion->updateR();
		}

		if (lastStage == PROP_LAST) {
			axion->sendGhosts(FIELD_M, COMM_SDRV);
			/* Last kick */
			LogMsg (VERB_PARANOID, "Warning: axion propagator not optimized yet for odd propagators, performance might be reduced");

			const double	c0 = c[nStages], maa = axion->AxionMassSq();

			loadparms(&ppar, axion);

			propThetaKernelXeon(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, 0., 2*BO, V   , precision, xBlock, yBlock, zBlock, wMod, VQcd);
			axion->sendGhosts(FIELD_M, COMM_WAIT);
			propThetaKernelXeon(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, 0., BO  , 2*BO, precision, xBlock, yBlock, zBlock, wMod, VQcd);
			if (V>BO)
			propThetaKernelXeon(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, 0., V   , V+BO, precision, xBlock, yBlock, zBlock, wMod, VQcd);
		}

	}

#ifdef USE_GRAV
	// Coupled conformal axion and Newtonian-potential CPU propagator
	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void PropClass<nStages, lastStage, VQcd>::tGravRunCpu(const double dz) {
		double *z = axion->zV();
		double *cD = d;
		const bool wMod = axion->Field() == FIELD_AXION_MOD;
		PropParms ppar;
		loadparms(&ppar, axion);
		const size_t BO = ppar.Ng*S;

		auto kick = [&](const void *m, const double coefficient,
		                const size_t begin, const size_t end) {
			if (!axion->Conformal() && wMod)
				updateVThetaAngularGravityXeon<true,VQcd>(
					m, axion->vCpu(), axion->gravCpu(), axion->gravPCpu(),
					ppar, dz, coefficient, begin, end, precision, axion->ThetaShift());
			else if (!axion->Conformal())
				updateVThetaAngularGravityXeon<false,VQcd>(
					m, axion->vCpu(), axion->gravCpu(), axion->gravPCpu(),
					ppar, dz, coefficient, begin, end, precision, axion->ThetaShift());
			else if (wMod)
				updateVThetaGravityXeon<true,VQcd>(
					m, axion->vCpu(), axion->gravCpu(), axion->gravPCpu(),
					ppar, dz, coefficient, begin, end, precision);
			else
				updateVThetaGravityXeon<false,VQcd>(
					m, axion->vCpu(), axion->gravCpu(), axion->gravPCpu(),
					ppar, dz, coefficient, begin, end, precision);
		};

		auto drift = [&](const void *m, void *mOut, const double coefficient) {
			if (!axion->Conformal() && wMod)
				updateMThetaAngularGravityXeon<true>(
					m, axion->vCpu(), mOut, axion->gravCpu(), axion->gravPCpu(),
					ppar, dz, coefficient, BO, V+BO, precision);
			else if (!axion->Conformal())
				updateMThetaAngularGravityXeon<false>(
					m, axion->vCpu(), mOut, axion->gravCpu(), axion->gravPCpu(),
					ppar, dz, coefficient, BO, V+BO, precision);
			else if (wMod)
				updateMThetaGravityXeon<true>(
					m, axion->vCpu(), mOut, axion->gravCpu(), axion->gravPCpu(),
					ppar, dz, coefficient, BO, V+BO, precision);
			else
				updateMThetaGravityXeon<false>(
					m, axion->vCpu(), mOut, axion->gravCpu(), axion->gravPCpu(),
					ppar, dz, coefficient, BO, V+BO, precision);
		};

		auto kickWithGhosts = [&](const FieldIndex fieldIndex, const void *m,
		                          const double coefficient) {
			axion->sendGhosts(fieldIndex, COMM_SDRV);
			axion->exchangeGravityGhosts(false);
			kick(m, coefficient, 2*BO, V);
			axion->sendGhosts(fieldIndex, COMM_WAIT);
			kick(m, coefficient, BO, 2*BO);
			if (V > BO)
				kick(m, coefficient, V, V+BO);
		};

		if (lastStage == PROP_FIRST) {
			const double d0 = d[0];
			drift(axion->mCpu(), axion->mCpu(), d0);
			*z += dz*d0;
			axion->updateR();
			cD = &(d[1]);
		}

		#pragma unroll
		for (int s = 0; s < nStages; s += 2) {
			loadparms(&ppar, axion);
			const double c1 = c[s];
			const double d1 = cD[s];
			kickWithGhosts(FIELD_M, axion->mCpu(), c1);
			drift(axion->mCpu(), axion->m2Cpu(), d1);
			*z += dz*d1;
			axion->updateR();

			loadparms(&ppar, axion);
			const double c2 = c[s+1];
			const double d2 = cD[s+1];
			kickWithGhosts(FIELD_M2, axion->m2Cpu(), c2);
			drift(axion->m2Cpu(), axion->mCpu(), d2);
			*z += dz*d2;
			axion->updateR();
		}

		if (lastStage == PROP_LAST) {
			loadparms(&ppar, axion);
			kickWithGhosts(FIELD_M, axion->mCpu(), c[nStages]);
		}
	}
#endif

	// Generic axion spectral propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::tSpecCpu	(const double dz) {

		double *z     = axion->zV();
		double *R     = axion->RV();
		auto	Lz    = axion->Depth();
		auto	Lx    = axion->Length();
		auto	lSize = axion->BckGnd()->PhysSize();

		auto	Sf = Lz*Lx;
		auto	dataLine = axion->DataSize()*Lx;

		char	*mO = static_cast<char *>(axion->mCpu())  + axion->Surf()*axion->DataSize();
		char	*mF = static_cast<char *>(axion->m2Cpu());

		const double fMom = -(4.*M_PI*M_PI)/(lSize*lSize*((double) axion->TotalSize()));

		if	(axion->Folded())
		{
			Folder	munge(axion);
			munge(UNFOLD_ALL);
		}

		#pragma unroll
		for (int s = 0; s<nStages; s++) {
			const double	c0 = c[s], d0 = d[s], maa = axion->AxionMassSq();

			#pragma omp parallel for schedule(static)
			for (size_t sl=0; sl<Sf; sl++) {
				auto	oOff = sl*axion->DataSize()*Lx;
				auto	fOff = sl*axion->DataSize()*(Lx+2);

				memcpy (mF+fOff, mO+oOff, dataLine);
			}

			applyLaplacian(axion);
			sPropThetaKernelXeon(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), R, dz, c0, d0, maa, fMom, Lx, S, V+S, precision);
			*z += dz*d[s];
			axion->updateR();
		}

		if (lastStage) {
			LogMsg (VERB_HIGH, "Warning: spectral propagator not optimized yet for odd propagators, performance might be reduced");

			const double	c0 = c[nStages], maa = axion->AxionMassSq();

			#pragma omp parallel for schedule(static)
			for (size_t sl=0; sl<Sf; sl++) {
				auto	oOff = sl*axion->DataSize()*Lx;
				auto	fOff = sl*axion->DataSize()*(Lx+2);
				memcpy (mF+fOff, mO+oOff, dataLine);
			}

			applyLaplacian(axion);
			sPropThetaKernelXeon(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), R, dz, c0, 0.0, maa, fMom, Lx, S, V+S, precision);
		}
		axion->setM2     (M2_DIRTY);
	}




	// Generic saxion propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::sRunCpu	(const double dz) {

LogMsg(VERB_PARANOID,"[GSP] ");
		double *z = axion->zV();

		PropParms ppar;
		loadparms(&ppar, axion);

		/* Returns ghost size region in slices */
		size_t BO = ppar.Ng*S;

		auto *cD  = d;

		if (lastStage == PROP_FIRST) {
			const double d0 = d[0];
			/* First drift no kick c = 0 */

			updateMXeon(axion->mCpu(), axion->vCpu(), ppar, dz, d0, BO, V+BO, precision, xBlock, yBlock, zBlock);
			*z += dz*d0;
			axion->updateR();
			cD = &(d[1]);
		}

		#pragma unroll
		for (int s = 0; s<nStages; s+=2) {

			loadparms(&ppar, axion);
			axion->sendGhosts(FIELD_M, COMM_SDRV);

			const double	c1 = c[s], c2 = c[s+1], d1 = cD[s], d2 = cD[s+1];

			propagateKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c1, d1, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts(FIELD_M, COMM_WAIT);
			propagateKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c1, d1, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			if (V>BO)
			propagateKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c1, d1, V   , V+BO, precision, xBlock, yBlock, zBlock);
			*z += dz*d1;
			axion->updateR();

			axion->sendGhosts(FIELD_M2, COMM_SDRV);

			loadparms(&ppar, axion);

			propagateKernelXeon<VQcd>(axion->m2Cpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c2, d2, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts(FIELD_M2, COMM_WAIT);
			propagateKernelXeon<VQcd>(axion->m2Cpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c2, d2, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			if (V>BO)
			propagateKernelXeon<VQcd>(axion->m2Cpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c2, d2, V   , V+BO, precision, xBlock, yBlock, zBlock);
			*z += dz*d2;
			axion->updateR();
		}

		if (lastStage == PROP_LAST) {
			axion->sendGhosts(FIELD_M, COMM_SDRV);
			loadparms(&ppar, axion);
			const double    c0 = c[nStages];

			propagateKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, 0.0, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts(FIELD_M, COMM_WAIT);
			propagateKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, 0.0, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			if (V>BO)
			propagateKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, 0.0, V   , V+BO, precision, xBlock, yBlock, zBlock);
		}

		axion->setM2     (M2_DIRTY);
	}




	// Generic saxion lowmem propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::lowCpu	(const double dz) {

LogMsg(VERB_PARANOID,"[GSPlowmem] ");

		double *z = axion->zV();

		PropParms ppar;
		loadparms(&ppar, axion);

		size_t BO = ppar.Ng*S;

		auto *cD  = d;

		if (lastStage == PROP_FIRST) {
			const double d0 = d[0];
			/* First drift no kick c = 0 */

			updateMXeon(axion->mCpu(), axion->vCpu(), ppar, dz, d0, BO, V+BO, precision, xBlock, yBlock, zBlock);
			*z += dz*d0;
			axion->updateR();
			cD = &(d[1]);
		}

		#pragma unroll
		for (int s = 0; s<nStages; s++) {

			loadparms(&ppar, axion);

			axion->sendGhosts(FIELD_M, COMM_SDRV);

			const double c0 = c[s], d0 = d[s];

			propagateKernelXeon<VQcd,false>(axion->mCpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c0, 0.0, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts(FIELD_M, COMM_WAIT);
			propagateKernelXeon<VQcd,false>(axion->mCpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c0, 0.0, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			if (V>BO)
			propagateKernelXeon<VQcd,false>(axion->mCpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c0, 0.0, V   , V+BO, precision, xBlock, yBlock, zBlock);

			updateMXeon(axion->mCpu(), axion->vCpu(), ppar, dz, d0, BO, V+BO, precision, xBlock, yBlock, zBlock);

			/*missing update M?*/
			*z += dz*d0;
			axion->updateR();
		}

		if (lastStage) {
			axion->sendGhosts(FIELD_M, COMM_SDRV);

			loadparms(&ppar, axion);

			const double c0 = c[nStages];

			propagateKernelXeon<VQcd,false>(axion->mCpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c0, 0.0, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts(FIELD_M, COMM_WAIT);
			propagateKernelXeon<VQcd,false>(axion->mCpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c0, 0.0, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			if (V>BO)
			propagateKernelXeon<VQcd,false>(axion->mCpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c0, 0.0, V   , V+BO, precision, xBlock, yBlock, zBlock);


		}
	}





	// Generic saxion spectral propagator
	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::sSpecCpu	(const double dz) {

		double *z = axion->zV();

		PropParms ppar;
		ppar.Ng     = axion->getNg();
		ppar.Lx     = Lx;
		ppar.PC     = axion->getCO();
		ppar.ood2a  = ood2;
		ppar.gamma  = axion->BckGnd()->Gamma();
		ppar.frw    = axion->BckGnd()->Frw();
		ppar.fMom1 = -(4.*M_PI*M_PI)/(axion->BckGnd()->PhysSize()*axion->BckGnd()->PhysSize()*((double) axion->TotalSize()));

		/* Returns ghost size region in slices */
		size_t BO = ppar.Ng*S;

		//debug
		if	(axion->Folded())
		{
			Folder	munge(axion);
			munge(UNFOLD_ALL);
		}

		#pragma unroll
		for (int s = 0; s<nStages; s++) {
			const double	c0 = c[s], d0 = d[s], maa = axion->AxionMassSq();

			applyLaplacian(axion);

			ppar.lambda = axion->LambdaP();
			ppar.massA2 = axion->AxionMassSq();
			ppar.R      = *axion->RV();
			ppar.Rpp    = axion->Rpp();

			sPropKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, d0, S, V+S, precision);
			*z += dz*d0;
			axion->updateR();
		}

		if (lastStage) {
			LogMsg (VERB_HIGH, "Warning: spectral propagator not optimized yet for odd propagators, performance might be reduced");

			const double	c0 = c[nStages], maa = axion->AxionMassSq();

			applyLaplacian(axion);

			ppar.lambda = axion->LambdaP();
			ppar.massA2 = axion->AxionMassSq();
			ppar.R      = *axion->RV();
			ppar.Rpp    = axion->Rpp();

			sPropKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, 0.0, S, V+S, precision);
		}
		axion->setM2     (M2_DIRTY);
	}





	// Generic saxion full spectral propagator (in Fourier space)
	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::sFpecCpu	(const double dz) {

		double *z = axion->zV();
		double *R = axion->RV();
		double cLmbda ;
		auto   lSize  = axion->BckGnd()->PhysSize();
		size_t Tz = axion->TotalDepth();

		const double fMom1 = (2.*M_PI)/(lSize);

		if (axion->Folded())
		{
			Folder munge(axion);
			munge(UNFOLD_ALL);
		}

		// If field is in configuration space transform to momentum space
		if	( !axion->MMomSpace() || !axion->VMomSpace() )
		{
			if (debug) LogOut("[fs] FT!\n");
			FTfield pelotas(axion);
			pelotas(FIELD_MV, FFT_FWD); // FWD is to send to momentum space transposed out
		}

		float *mmm = static_cast<float *>(axion->mStart());
		float *vvv = static_cast<float *>(axion->vCpu());
		float *mm2 = static_cast<float *>(axion->m2Cpu());

		#pragma unroll
		for (int s = 0; s<nStages; s++) {
			const double	c0 = c[s], d0 = d[s], maa = axion->AxionMassSq();

			// computes m into m2 in configuration space
			FTfield pelota(axion);
			pelota(FIELD_MTOM2, FFT_BCK); // BCK is to send to conf space

			// computes acceleration
			cLmbda = axion->LambdaP();

			/* computes the acceleration in configuration space */

			// LogOut("[fs] m  values %e %e %e %e \n",mmm[0],mmm[1],mmm[2],mmm[3]);
			// LogOut("[fs] v  values %e %e %e %e \n",vvv[0],vvv[1],vvv[2],vvv[3]);
			// LogOut("[fs] m2 values %e %e %e %e \n",mm2[0],mm2[1],mm2[2],mm2[3]);
			LogFlush();
			fsAccKernelXeon<VQcd>(axion->vCpu(), axion->m2Cpu(), R, dz, c0, d0, ood2, cLmbda, maa, gamma, fMom1, Lx, S, V+S, precision);
			// LogOut("[fs] ac values %e %e %e %e \n",mm2[0],mm2[1],mm2[2],mm2[3]);

			if (debug) LogOut("[fs] accelerated \n");
			pelota(FIELD_M2TOM2, FFT_FWD); // FWD sends M2 to mom space
			if (debug) LogOut("[fs] fff \n");
			/* kicks in momentum space */
			// LogOut("[fs] ac momspace %e %e %e %e \n",mm2[0],mm2[1],mm2[2],mm2[3]);
			const double intemas3  =  axion->IAxionMassSqn(*z,*z + dz*d0,3);
			const double iintemas3 = axion->IIAxionMassSqn(*z,*z + dz*d0,3);
			const double shift = axion->Saskia();
			fsPropKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), R, dz, c0, d0, intemas3, iintemas3, shift, fMom1, Lx, Tz, precision);

			*z += dz*d0;
			axion->updateR();

		}

		if (lastStage) {
			LogMsg (VERB_HIGH, "Warning: fspectral propagator not working for odd propagators");
		}

		axion->setM2     (M2_DIRTY);
	}



	// // Generic Axion full spectral propagator (in Fourier space)
	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::tFpecCpu	(const double dz) {

		PropParms ppar;
		ppar.ood2a  = ood2;
		ppar.Lx     = axion->Length();
		ppar.Tz     = axion->TotalDepth();
		ppar.frw    = axion->BckGnd()->Frw();
		ppar.fMom1  = (2.*M_PI)/(axion->BckGnd()->PhysSize());

		/* Returns volume size region including padding! */
		size_t VD = (axion->Length()+2)*axion->Length()*axion->Depth();

		if (axion->Folded())
		{
			Folder munge(axion);
			munge(UNFOLD_ALL);
		}

		// If field is in configuration space, pad, transform to momentum space, unghost
		if	( !axion->MMomSpace() || !axion->VMomSpace() )
		{
			if (debug) LogOut("[fs] FT!\n");
			FTfield pelotas(axion);
			pelotas(FIELD_MV, FFT_FWD); // FWD is to send to momentum space transposed out
		}

		float *mmm = static_cast<float *>(axion->mCpu());
		float *vvv = static_cast<float *>(axion->vCpu());
		float *mm2 = static_cast<float *>(axion->m2Cpu());

		#pragma unroll
		for (int s = 0; s<nStages; s++) {
			const double	c0 = c[s], d0 = d[s];
			ppar.massA2 = axion->AxionMassSq();
			ppar.ct     = *axion->zV();
			ppar.R      = *axion->RV();
			ppar.Rpp    = axion->Rpp();

			// LogOut("[fs] m  values %.2e %.2e %.2e %.2e \n",mmm[0],mmm[1],mmm[2],mmm[3]);
			// LogOut("[fs] v  values %.2e %.2e %.2e %.2e \n",vvv[0],vvv[1],vvv[2],vvv[3]);
			// LogOut("[fs] m2 values %.2e %.2e %.2e %.2e \n",mm2[0],mm2[1],mm2[2],mm2[3]);

			// computes m into m2 in configuration space
			FTfield pelota(axion);
			pelota(FIELD_MTOM2, FFT_BCK); // BCK is to send to conf space

			// LogOut("[fs] m2 values %.2e %.2e %.2e %.2e \n",mm2[0],mm2[1],mm2[2],mm2[3]);

			/* computes the acceleration in configuration space */
			fsAccKernelThetaXeon<VQcd>(axion->m2Cpu(), ppar, 0, VD, precision);
			// LogOut("[fs] ac values %.2e %.2e %.2e %.2e \n",mm2[0],mm2[1],mm2[2],mm2[3]);

			pelota(FIELD_M2TOM2, FFT_FWD); // FWD sends M2 to mom space
			/* kicks in momentum space */
			// LogOut("[fs] ac momspace %.2e %.2e %.2e %.2e \n",mm2[0],mm2[1],mm2[2],mm2[3]);
			fsPropKernelThetaXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, d0, precision);

			*axion->zV() += dz*d0;
			axion->updateR();

		}

		if (lastStage) {
			LogMsg (VERB_HIGH, "Warning: fspectral propagator not working for odd propagators");
		}

		axion->setM2     (M2_DIRTY);
	}




	// Generic Naxion propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::nRunCpu	(const double dz) {

		PropParms ppar;
		ppar.Ng    = axion->getNg();
		ppar.ood2a = ood2;
		ppar.PC    = axion->getCO();
		ppar.Lx    = Lx;
		ppar.frw   = axion->BckGnd()->Frw();
		ppar.beta  = axion->BckGnd()->ICData().beta;
		/* Returns ghost size region in slices */
		size_t BO = ppar.Ng*S;
		size_t CO = V-2*ppar.Ng*S;

		LogMsg(VERB_PARANOID,"[propNax] Ng %d",ppar.Ng);

		#pragma unroll
		for (int s = 0; s<nStages; s+=2) {

			axion->sendGhosts(FIELD_M, COMM_SDRV);

			const double	c1 = c[s], c2 = c[s+1], d1 = d[s], d2 = d[s+1];

			ppar.ct     = *axion->zV();
			ppar.R      = *axion->RV();
			ppar.massA  = axion->AxionMass();
			propagateNaxKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c1, d1, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts(FIELD_M, COMM_WAIT);
			propagateNaxKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c1, d1, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			propagateNaxKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c1, d1, V   , V+BO, precision, xBlock, yBlock, zBlock);
			*axion->zV() += dz*d1;
			axion->updateR();

			axion->sendGhosts(FIELD_M2, COMM_SDRV);

			ppar.ct     = *axion->zV();
			ppar.R      = *axion->RV();
			ppar.massA  = axion->AxionMass();
			propagateNaxKernelXeon<VQcd>(axion->m2Cpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c2, d2, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts(FIELD_M2, COMM_WAIT);
			propagateNaxKernelXeon<VQcd>(axion->m2Cpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c2, d2, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			propagateNaxKernelXeon<VQcd>(axion->m2Cpu(), axion->vCpu(), axion->mCpu(), ppar, dz, c2, d2, V   , V+BO, precision, xBlock, yBlock, zBlock);
			*axion->zV() += dz*d2;
			axion->updateR();
		}

		if (lastStage) {
			axion->sendGhosts(FIELD_M, COMM_SDRV);

			const double	c0 = c[nStages];
			/* Last kick but not drift d = 0 */
			ppar.ct     = *axion->zV();
			ppar.R      = *axion->RV();
			ppar.massA  = axion->AxionMass();
			propagateNaxKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, 0.0, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts(FIELD_M, COMM_WAIT);
			propagateNaxKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, 0.0, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			propagateNaxKernelXeon<VQcd>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, dz, c0, 0.0, V   , V+BO, precision, xBlock, yBlock, zBlock);

		}
		axion->setM2     (M2_DIRTY);
	}




	// Generic Paxion propagator

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void	PropClass<nStages, lastStage, VQcd>::pRunCpu	(const double dz) {

		PropParms ppar;
		loadparms(&ppar, axion);
		// ppar.n      = axion->BckGnd()->DlogMARDlogct(ppar.ct);

		/* Returns ghost size region in slices */
		size_t BO = ppar.Ng*S;

		LogMsg(VERB_HIGH,"[propPax] dt %e Ng %d ood2 %e beta %f n %e PC %f %f %f ",
			dz, ppar.Ng,ppar.ood2a,ppar.beta,ppar.n,ppar.PC[0],ppar.PC[1],ppar.PC[2]);

		void *nada;
		ppar.sign   = 1;
		ppar.grav   = axion->BckGnd()->ICData().grav; /*TODO*/
		if (gravity){
			calculateGraviPotential	();
			propagatePaxKernelXeon<KIDI_POT_GRAV>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, 0.5*dz, BO,   V+BO, precision, xBlock, yBlock, zBlock);
		} else
			propagatePaxKernelXeon<KIDI_POT>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, 0.5*dz, BO,   V+BO, precision, xBlock, yBlock, zBlock);

		#pragma unroll
		for (int s = 0; s<nStages; s++) {

			axion->sendGhosts2(FIELD_M, COMM_SDRV);

			const double	c1 = c[s], d1 = d[s];

			loadparms(&ppar, axion);
			// ppar.n      = axion->BckGnd()->DlogMARDlogct(ppar.ct);
			ppar.sign   = 1;
			/*updates v(2) with m(1) lap data and NL function */
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(), axion->vCpu(), nada, ppar, dz*c1, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts2(FIELD_M, COMM_WAIT);
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(), axion->vCpu(), nada, ppar, dz*c1, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(), axion->vCpu(), nada, ppar, dz*c1, V   , V+BO, precision, xBlock, yBlock, zBlock);

			axion->sendGhosts2(FIELD_V, COMM_SDRV);

			loadparms(&ppar, axion);
			// ppar.n      = axion->BckGnd()->DlogMARDlogct(ppar.ct);
			ppar.sign   = -1;

			propagatePaxKernelXeon<KIDI_LAP>(axion->vCpu(), axion->mCpu(), nada, ppar, dz*d1, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts2(FIELD_V, COMM_WAIT);
			propagatePaxKernelXeon<KIDI_LAP>(axion->vCpu(), axion->mCpu(), nada, ppar, dz*d1, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			propagatePaxKernelXeon<KIDI_LAP>(axion->vCpu(), axion->mCpu(), nada, ppar, dz*d1, V   , V+BO, precision, xBlock, yBlock, zBlock);
			*axion->zV() += dz*d1;
			axion->updateR();
		}

		if (lastStage) {
			axion->sendGhosts(FIELD_M, COMM_SDRV);

			const double	c0 = c[nStages];
			/* Last kick but not drift d = 0 */
			loadparms(&ppar, axion);
			// ppar.n      = axion->BckGnd()->DlogMARDlogct(ppar.ct);	
			ppar.sign   = 1;
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(), axion->vCpu(), nada, ppar, dz*c0, 2*BO, V   , precision, xBlock, yBlock, zBlock);
			axion->sendGhosts(FIELD_M, COMM_WAIT);
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(), axion->vCpu(), nada, ppar, dz*c0, BO  , 2*BO, precision, xBlock, yBlock, zBlock);
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(), axion->vCpu(), nada, ppar, dz*c0, V   , V+BO, precision, xBlock, yBlock, zBlock);

		}

		loadparms(&ppar, axion);
		// ppar.n      = axion->BckGnd()->DlogMARDlogct(ppar.ct);	
		ppar.sign   = 1;	

		if (gravity){
			calculateGraviPotential	();
			propagatePaxKernelXeon<KIDI_POT_GRAV>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, 0.5*dz, BO,   V+BO, precision, xBlock, yBlock, zBlock);
		} else
			propagatePaxKernelXeon<KIDI_POT>(axion->mCpu(), axion->vCpu(), axion->m2Cpu(), ppar, 0.5*dz, BO,   V+BO, precision, xBlock, yBlock, zBlock);

	}

#ifdef USE_GRAV
	// WKB paxion in an externally evolved Newtonian potential (CPU).
	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	void PropClass<nStages, lastStage, VQcd>::pGravRunCpu(const double dz) {
		PropParms ppar;
		loadparms(&ppar,axion);
		const size_t BO=ppar.Ng*S, begin=BO, end=V+BO;
		void *unused=nullptr;

		ppar.sign=1;
		propagatePaxKernelXeon<KIDI_POT>(axion->mCpu(),axion->vCpu(),unused,
			ppar,0.5*dz,begin,end,precision,xBlock,yBlock,zBlock);
		rotatePaxionGravityXeon(axion->mCpu(),axion->vCpu(),axion->gravCpu(),
			ppar,0.5*dz,begin,end,precision);

		#pragma unroll
		for (int s=0;s<nStages;++s) {
			const double c1=c[s], d1=d[s];
			loadparms(&ppar,axion);
			axion->exchangeGravityGhosts(false);
			updatePaxionGravityMomentumXeon(axion->gravCpu(),axion->gravPCpu(),
				ppar,dz,c1,begin,end,precision);

			ppar.sign=1;
			axion->sendGhosts2(FIELD_M,COMM_SDRV);
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(),axion->vCpu(),unused,
				ppar,dz*c1,2*BO,V,precision,xBlock,yBlock,zBlock);
			axion->sendGhosts2(FIELD_M,COMM_WAIT);
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(),axion->vCpu(),unused,
				ppar,dz*c1,BO,2*BO,precision,xBlock,yBlock,zBlock);
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(),axion->vCpu(),unused,
				ppar,dz*c1,V,end,precision,xBlock,yBlock,zBlock);

			loadparms(&ppar,axion);
			ppar.sign=-1;
			axion->sendGhosts2(FIELD_V,COMM_SDRV);
			propagatePaxKernelXeon<KIDI_LAP>(axion->vCpu(),axion->mCpu(),unused,
				ppar,dz*d1,2*BO,V,precision,xBlock,yBlock,zBlock);
			axion->sendGhosts2(FIELD_V,COMM_WAIT);
			propagatePaxKernelXeon<KIDI_LAP>(axion->vCpu(),axion->mCpu(),unused,
				ppar,dz*d1,BO,2*BO,precision,xBlock,yBlock,zBlock);
			propagatePaxKernelXeon<KIDI_LAP>(axion->vCpu(),axion->mCpu(),unused,
				ppar,dz*d1,V,end,precision,xBlock,yBlock,zBlock);
			updatePaxionGravityFieldXeon(axion->gravCpu(),axion->gravPCpu(),
				dz,d1,begin,end,precision);
			*axion->zV() += dz*d1;
			axion->updateR();
		}

		if (lastStage == PROP_LAST) {
			loadparms(&ppar,axion);
			const double c0=c[nStages];
			axion->exchangeGravityGhosts(false);
			updatePaxionGravityMomentumXeon(axion->gravCpu(),axion->gravPCpu(),
				ppar,dz,c0,begin,end,precision);
			ppar.sign=1;
			axion->sendGhosts2(FIELD_M,COMM_SDRV);
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(),axion->vCpu(),unused,
				ppar,dz*c0,2*BO,V,precision,xBlock,yBlock,zBlock);
			axion->sendGhosts2(FIELD_M,COMM_WAIT);
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(),axion->vCpu(),unused,
				ppar,dz*c0,BO,2*BO,precision,xBlock,yBlock,zBlock);
			propagatePaxKernelXeon<KIDI_LAP>(axion->mCpu(),axion->vCpu(),unused,
				ppar,dz*c0,V,end,precision,xBlock,yBlock,zBlock);
		}

		loadparms(&ppar,axion);
		ppar.sign=1;
		rotatePaxionGravityXeon(axion->mCpu(),axion->vCpu(),axion->gravCpu(),
			ppar,0.5*dz,begin,end,precision);
		propagatePaxKernelXeon<KIDI_POT>(axion->mCpu(),axion->vCpu(),unused,
			ppar,0.5*dz,begin,end,precision,xBlock,yBlock,zBlock);
	}
#endif


/* Theta linear mode propagator CPU */

template<const int nStages, const PropStage lastStage, VqcdType VQcd>
void PropClass<nStages, lastStage, VQcd>::pModeRunCpu(const double dz) {
	propagatePaxionModesCpu(axion,dz);
	*axion->zV() += dz;
	axion->updateR();
}

#ifdef USE_GPU
template<const int nStages, const PropStage lastStage, VqcdType VQcd>
void PropClass<nStages, lastStage, VQcd>::pModeRunGpu(const double dz) {
	propagatePaxionModesGpu(axion,dz);
	*axion->zV() += dz;
	axion->updateR();
}
#endif

template<const int nStages, const PropStage lastStage, VqcdType VQcd>
void	PropClass<nStages, lastStage, VQcd>::tModeRunCpu	(const double dz) {
	double *z  = axion->zV();
	double *cD = d;
	const bool useEpsilonZeroMode = axion->EpsilonZeroMode();

	PropParms ppar;

	// it only works for propagators iwthout first or last step
	#pragma unroll
	for (int s = 0; s<nStages; s+=2) {

		const double c1 = c[s], c2 = c[s+1], d1 = cD[s], d2 = cD[s+1];

		loadparms(&ppar, axion);

		propLinearModeKernelXeon(axion->m_aCpu(), axion->v_aCpu(), axion->m2_aCpu(),
		axion->g_aCpu(),axion->k_Cpu(),axion->k2_Cpu(),
		axion->epsilonV(), axion->epsilonPV(), useEpsilonZeroMode,
		ppar, dz, c1, d1);
		*z += dz*d1;
		axion->updateR();
		if (useEpsilonZeroMode)
		{
			const double theta0 = std::acos(-1.0) - *axion->epsilonV();
			const double theta0p = -*axion->epsilonPV();
			const double R = *axion->RV();
			const double conformalHubble = axion->BckGnd()->Rp(*z);
			static_cast<double*>(axion->m2_aCpu())[0] = R*theta0;
			static_cast<double*>(axion->v_aCpu())[0] =
				R*(theta0p + conformalHubble*theta0);
		}

		loadparms(&ppar, axion);

		propLinearModeKernelXeon(axion->m2_aCpu(), axion->v_aCpu(), axion->m_aCpu(),
		axion->g_aCpu(),axion->k_Cpu(),axion->k2_Cpu(),
		axion->epsilonV(), axion->epsilonPV(), useEpsilonZeroMode,
		ppar, dz, c2, d2);
		*z += dz*d2;
		axion->updateR();
		if (useEpsilonZeroMode)
		{
			const double theta0 = std::acos(-1.0) - *axion->epsilonV();
			const double theta0p = -*axion->epsilonPV();
			const double R = *axion->RV();
			const double conformalHubble = axion->BckGnd()->Rp(*z);
			static_cast<double*>(axion->m_aCpu())[0] = R*theta0;
			static_cast<double*>(axion->v_aCpu())[0] =
				R*(theta0p + conformalHubble*theta0);
		}
	}
}

#ifdef USE_GPU
template<const int nStages, const PropStage lastStage, VqcdType VQcd>
void PropClass<nStages, lastStage, VQcd>::tModeRunGpu(const double dz) {
	double *z = axion->zV();
	const bool useEpsilonZeroMode = axion->EpsilonZeroMode();
	PropParms ppar;

	/* Match the CPU RKN splitting exactly; only the radial mode packets live
	 * on the device.  epsilon0 is two host scalars and is synchronized into
	 * the device zero-mode slot after each stage. */
	#pragma unroll
	for (int s = 0; s < nStages; s += 2) {
		const double c1 = c[s], c2 = c[s+1];
		const double d1 = d[s], d2 = d[s+1];

		loadparms(&ppar,axion);
		propagateThetaModesGpu(axion,axion->m_aGpu(),axion->m2_aGpu(),
		                       ppar,dz,c1,d1);
		*z += dz*d1;
		axion->updateR();
		if (useEpsilonZeroMode) {
			const double theta0 = std::acos(-1.0)-*axion->epsilonV();
			const double theta0p = -*axion->epsilonPV();
			const double R = *axion->RV();
			const double H = axion->BckGnd()->Rp(*z);
			setThetaModeBackgroundGpu(axion->m2_aGpu(),axion->v_aGpu(),
			                          R*theta0,R*(theta0p+H*theta0));
		}

		loadparms(&ppar,axion);
		propagateThetaModesGpu(axion,axion->m2_aGpu(),axion->m_aGpu(),
		                       ppar,dz,c2,d2);
		*z += dz*d2;
		axion->updateR();
		if (useEpsilonZeroMode) {
			const double theta0 = std::acos(-1.0)-*axion->epsilonV();
			const double theta0p = -*axion->epsilonPV();
			const double R = *axion->RV();
			const double H = axion->BckGnd()->Rp(*z);
			setThetaModeBackgroundGpu(axion->m_aGpu(),axion->v_aGpu(),
			                          R*theta0,R*(theta0p+H*theta0));
		}
	}
}
#endif






	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	double	PropClass<nStages, lastStage, VQcd>::cFlops	(const PropcType spec) {
		switch (spec)
		{
			case PROPC_BASE:
			{
				double lapla = 18.0 * axion->getNg();

				/* TODO GENERALISE */
				switch (axion->Field()) {
					case FIELD_SAXION:
						switch (VQcd & V_TYPE) {

							default:
							case V_QCD1_PQ1:
								return	(1e-9 * ((double) axion->Size()) * ((24.+lapla) * ((double) nStages) + (lastStage ? (20.+lapla) : 0.)));
								break;

							case V_QCD0_PQ1:
								return	(1e-9 * ((double) axion->Size()) * ((22.+lapla) * ((double) nStages) + (lastStage ? (18.+lapla) : 0.)));
								break;

							case V_QCDV_PQ1:
								return	(1e-9 * ((double) axion->Size()) * ((27.+lapla) * ((double) nStages) + (lastStage ? (23.+lapla) : 0.)));
								break;

							case V_QCD1_PQ2:
								return	(1e-9 * ((double) axion->Size()) * ((26.+lapla) * ((double) nStages) + (lastStage ? (22.+lapla) : 0.)));
								break;

							case V_QCD1_PQ2_RHO:
								return	(1e-9 * ((double) axion->Size()) * ((32.+lapla) * ((double) nStages) + (lastStage ? (28.+lapla) : 0.)));
								break;

							case V_QCD2_PQ1:
								return	(1e-9 * ((double) axion->Size()) * ((25.+lapla) * ((double) nStages) + (lastStage ? (23.+lapla) : 0.))); //check the laststage?
								break;

							case V_QCDL_PQ1:
								return	(1e-9 * ((double) axion->Size()) * ((25.+lapla) * ((double) nStages) + (lastStage ? (25.+lapla) : 0.))); //check the laststage?
								break;
						}
						break;

					case FIELD_AXION:
					case FIELD_AXION_MOD:				// Seguro??
						lapla = 8.0 * axion->getNg();
						return	(1e-9 * ((double) axion->Size()) * ( (10.0 + lapla) * ((double) nStages) + (lastStage ? (8.0 + lapla) : 0.)));
						break;

					default:
					case FIELD_WKB:
						return	0.;
						break;
				}
			}
			break;

			case PROPC_SPEC:
			case PROPC_FSPEC:
		 	{
				switch (axion->Field()) {
					case FIELD_SAXION: {
						auto &planFFT   = AxionFFT::fetchPlan("SpSx");
						double fftFlops = planFFT.GFlops(FFT_FWDBCK) * (((double) nStages) + (lastStage ? 1. : 0.));
						switch (VQcd & V_TYPE) {	//FIXME Wrong for most propagators
							default:
							case V_QCD1_PQ1:
								return	(1e-9 * ((double) axion->Size()) * ((26. + 1.) * ((double) nStages) + (lastStage ? 22. + 1. : 0.)
									) + fftFlops);//+ 5.*1.44695*log(((double) axion->Size()))));
								break;

							case V_QCDV_PQ1:
								return	(1e-9 * ((double) axion->Size()) * ((29. + 1.) * ((double) nStages) + (lastStage ? 25. + 1. : 0.)
									) + fftFlops);//+ 5.*1.44695*log(((double) axion->Size()))));
								break;

							case V_QCD1_PQ2:
								return	(1e-9 * ((double) axion->Size()) * ((26. + 1.) * ((double) nStages) + (lastStage ? 22. + 1. : 0.)
									) + fftFlops);//+ 5.*1.44695*log(((double) axion->Size()))));
								break;
						}
					}
					break;

					case FIELD_AXION:
					case FIELD_AXION_MOD: {	// Seguro??
						auto &planFFT   = AxionFFT::fetchPlan("SpSx");
						double fftFlops = planFFT.GFlops(FFT_FWDBCK) * (((double) nStages) + (lastStage ? 1. : 0.));
						return	(1e-9 * ((double) axion->Size()) * (21. * ((double) nStages) + (lastStage ? 13. : 0.)
							) + fftFlops);//+ 2.5*1.44695*log(((double) axion->Size()))));
					}
					break;

					default:
					case FIELD_WKB:
					return	0.;
				}
				}
				break;
		} // end final switch

		return	0.;
	}

	template<const int nStages, const PropStage lastStage, VqcdType VQcd>
	double	PropClass<nStages, lastStage, VQcd>::cBytes	(const PropcType spec) {

		double lapla = 1.0  + 6.0 * axion->getNg();

		switch (spec)
		{
			case PROPC_BASE:
				/* All current real-space base propagators use this same traffic
				 * estimate.  The old nested switch had no compound statement:
				 * FIELD_PAXION therefore fell out of this non-void function and,
				 * with optimisation enabled, reached the compiler's UD2 trap. */
				return (1e-9 * ((double) (axion->Size()*axion->DataSize()))
				        * ((3. + lapla) * ((double) nStages)
				           + (lastStage ? (2. + lapla) : 0.)));

			case PROPC_SPEC:
			case PROPC_FSPEC:
				return	(1e-9 * ((double) (axion->Size()*axion->DataSize())) * ((6. + 4.) * ((double) nStages) + (lastStage ? 6. + 3. : 0.) + 2.));
			break;
		}

		return 0.;
	}

	void loadparms(PropParms *pipar, Scalar *axion)
	{
		// moved to scalar class
		axion->loadParms(pipar);

		// (*pipar).lambda = axion->LambdaP();
		// (*pipar).massA2 = axion->AxionMassSq();
		// (*pipar).massA  = axion->AxionMass();
		// (*pipar).R      = *axion->RV();
		// (*pipar).Rpp    = axion->Rpp();
		// (*pipar).Rp     = axion->BckGnd()->Rp(*axion->zV());
		// (*pipar).ct     = *axion->zV();

		// (*pipar).beta   = axion->BckGnd()->ICData().beta;
		// (*pipar).n      = axion->BckGnd()->DlogCHIlogT(*axion->zV());

		// (*pipar).Ng     = axion->getNg();
		// (*pipar).Lap    = axion->getLap();
		// (*pipar).Lx     = axion->NX();
		// (*pipar).Ly     = axion->NY();
		// (*pipar).Lz     = axion->NZ();
		// (*pipar).Tz     = axion->TZ();
		// (*pipar).PC     = axion->getCO();
		// (*pipar).PCp    = axion->getCOp();
		// (*pipar).ood2a  = 1./(axion->Delta()*axion->Delta());
		// (*pipar).gamma  = axion->BckGnd()->Gamma();
		// (*pipar).frw    = axion->BckGnd()->Frw();
		// (*pipar).dectime= axion->BckGnd()->DecTime();
		// (*pipar).RPQ    = axion->BckGnd()->RPQ();
		// (*pipar).nmodes = axion->NModes();
		// (*pipar).rhsoff = axion->BckGnd()->ICData().lme_no_rhs;

		// (*pipar).FAT = axion->BckGnd()->FAT();
		// (*pipar).msa = axion->BckGnd()->MMa(); // for paxion

	}
#endif
