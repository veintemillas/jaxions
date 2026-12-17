#include<cstdlib>
#include<cstring>
#include<complex>
#include<chrono>
#include<algorithm>

#include"enum-field.h"
#include"fft/fftCuda.h"
#include"fft/fftCode.h"
#include "scalar/folder.h"



#include"scalar/scalarField.h"

#include"comms/comms.h"
//#include"scalar/varNQCD.h"

#ifdef	USE_GPU
	#include<cuda.h>
	#include<cuda_runtime.h>
	#include "cudaErrors.h"
	#include "scalar/adaptiveTimeGpu.h"
#endif

#include<mpi.h>
#include<omp.h>

#include "utils/utils.h"
#include "gen/genConf.h"

using namespace std;
using namespace profiler;

#define printMpi(...) do {		\
	if (!commRank()) {		\
	  printf(__VA_ARGS__);  	\
	  fflush(stdout); }		\
}	while (0)

#define NMPICHUNK 10

const std::complex<double> I(0.,1.);
const std::complex<float> If(0.,1.);


	Scalar::Scalar(Cosmos *cm, const size_t nLx, const size_t nLz, FieldPrecision prec, DeviceType dev, const double zI, bool lowmem, const int nSp, FieldType newType, LambdaType lType, size_t Ngg)
		: nSplit(nSp), lap(Ngg), device(dev), precision(prec), fieldType(newType), lambdaType(lType), lowmem(lowmem)
{

	Ng   = Ngg;
	Ng_v = Ngg; /* Space can be saved in NON-PAXION SIMs*/

	Nx     = cm->ICData().Nx; // nLx; 		 // n1
	Nz     = cm->ICData().Nz; // nLz;      // Lz
#ifdef USE_2DCYL
	if (Nz <= 1){  // CYL in XY plane
		Nz     = 1;
		Ng     = 1;  // we just need one!
	}	else {
		Ny     = 1; // CYL in XZ plane for MPI
	}
#else
	Ny     = cm->ICData().Ny > 0? cm->ICData().Ny : Nx;
#endif

	Nz_g   = Nz+2*Ng;  // Ez
	Nxy    = Nx * Ny ; // n2
	Nxyz   = Nxy * Nz; // n3
	Tz     = Nz*nSp;
	Nz_g   = nLz + 2*Ng;      // Ez
	Nxyz_g = Nxy*(Nz + 2*Ng); // v3
	size_t Nxyz_g_v = Nxy*(Nz + 2*Ng_v);

	Profiler &prof = getProfiler(PROF_SCALAR);

	lowmemgpu = lowmemGPU;
	prof.start();

	LogMsg(VERB_NORMAL,"[sca] Constructor Scalar Nx,Ny,Nz (%d %d %d)",Nx,Ny,Nz);
	LogMsg(VERB_NORMAL,"[sca] nSplit       =  %d ",nSplit);
	LogMsg(VERB_NORMAL,"[sca] Field Type   =  %d (SAX/AX/WKB %d/%d/%d) ",newType,FIELD_SAXION,FIELD_AXION,FIELD_WKB);
	// LogMsg(VERB_NORMAL,"[sca] Lambda Type  =  %d (FIXED/Z2 %d/%d) ",lType,LAMBDA_FIXED,LAMBDA_Z2);
	LogMsg(VERB_NORMAL,"[sca] Precision    =  %d (SINGLE/DOUBLE %d/%d)",prec,FIELD_SINGLE,FIELD_DOUBLE);
	LogMsg(VERB_NORMAL,"[sca] Device       =  %d (CPU/GPU %d/%d)",dev,DEV_CPU,DEV_GPU);
	LogMsg(VERB_NORMAL,"[sca] Lowmem       =  %d ",lowmem);
	LogMsg(VERB_NORMAL,"[sca] LowmemGPU    =  %d %d ",lowmemGPU,lowmemgpu);
	LogMsg(VERB_NORMAL,"[sca] Nghost       =  %d (%d in the v - field)", Ng,Ng_v);
	LogMsg(VERB_NORMAL,"[sca] Laplacian     = %d ", lap);

	if (cm == nullptr) {
		LogError("Error: no cosmological background defined!. Will exit with errors.");
		prof.stop();
		endComms();
		exit(1);
	}

	bckgnd = cm;
#ifdef USE_GRAV
	gravityEnabled = true;
#else
	gravityEnabled = false;
#endif

	size_t nData;

	msa = sqrt(2.*bckgnd->Lambda())*bckgnd->PhysSize()/((double) Nx);



	LogMsg(VERB_NORMAL,"[sca] ZThRes  () %e",cm->ZThRes  ());
	LogMsg(VERB_NORMAL,"[sca] ZRestore() %e",cm->ZRestore());
	LogMsg(VERB_NORMAL,"[sca] PhysSize() %e",cm->PhysSize());
	LogMsg(VERB_NORMAL,"[sca] Lambda  () %e",cm->Lambda  ());
	LogMsg(VERB_NORMAL,"[sca] LamZ2Exp() %e",cm->LamZ2Exp());
	LogMsg(VERB_NORMAL,"[sca] Indi3   () %e",cm->Indi3   ());
	if (cm->UeC()){
		LogMsg(VERB_NORMAL,"[sca] using QCD cosmology!");
		cm->Setup();
	}
	else {
		LogMsg(VERB_NORMAL,"[sca] Gamma   () %e",cm->Gamma   ());
		LogMsg(VERB_NORMAL,"[sca] QcdExp  () %e",cm->QcdExp  ());
		LogMsg(VERB_NORMAL,"[sca] QcdPot  () %d",cm->QcdPot  ());
		LogMsg(VERB_NORMAL,"[sca] Frw     () %e",cm->Frw     ());
		LogMsg(VERB_NORMAL,"[sca] Mink    () %d",cm->Mink    ());
	}
	LogMsg(VERB_NORMAL,"[sca] ic.Nghost   %d",cm->ICData().Nghost   );
	LogMsg(VERB_NORMAL,"[sca] ic.icdrule  %d",cm->ICData().icdrule  );
	LogMsg(VERB_NORMAL,"[sca] ic.preprop  %d",cm->ICData().preprop  );
	LogMsg(VERB_NORMAL,"[sca] ic.icstudy  %d",cm->ICData().icstudy  );
	LogMsg(VERB_NORMAL,"[sca] ic.prepstL  %e",cm->ICData().prepstL  );
	LogMsg(VERB_NORMAL,"[sca] ic.prepcoe  %e",cm->ICData().prepcoe  );
	LogMsg(VERB_NORMAL,"[sca] ic.pregammo %e",cm->ICData().pregammo );
	LogMsg(VERB_NORMAL,"[sca] ic.prelZ2e  %e",cm->ICData().prelZ2e  );
	LogMsg(VERB_NORMAL,"[sca] ic.prevtype %d",cm->ICData().prevtype );
	LogMsg(VERB_NORMAL,"[sca] ic.normcore %d",cm->ICData().normcore );
	LogMsg(VERB_NORMAL,"[sca] ic.alpha    %e",cm->ICData().alpha    );
	LogMsg(VERB_NORMAL,"[sca] ic.siter    %d",cm->ICData().siter    );
	LogMsg(VERB_NORMAL,"[sca] ic.kcr      %e",cm->ICData().kcr      );
	LogMsg(VERB_NORMAL,"[sca] ic.kMax     %d",cm->ICData().kMax     );
	LogMsg(VERB_NORMAL,"[sca] ic.mode0    %e",cm->ICData().mode0    );
	LogMsg(VERB_NORMAL,"[sca] ic.beta     %e",cm->ICData().beta     );
	LogMsg(VERB_NORMAL,"[sca] ic.zi       %e",cm->ICData().zi       );
	LogMsg(VERB_NORMAL,"[sca] ic.logi     %e",cm->ICData().logi     );
	LogMsg(VERB_NORMAL,"[sca] ic.cType    %d",cm->ICData().cType    );
	LogMsg(VERB_NORMAL,"[sca] ic.smvarTy  %d",cm->ICData().smvarType);
	LogMsg(VERB_NORMAL,"[sca] ic.mocoty   %d",cm->ICData().mocoty   );

	folded 	   = false;
	M2folded 	 = false;
	eReduced   = false;
	mmomspace 	 = false;
	vmomspace 	 = false;

	setCO(lap);


	switch (fieldType)
	{
		case FIELD_SAXION:
		case FIELD_SX_RD:
		case FIELD_NAXION:
			nData = 2;
			break;

		case FIELD_AXION_MOD:
		case FIELD_AX_MOD_RD:
		case FIELD_AXION:
		case FIELD_AX_RD:
		case FIELD_WKB:
		case FIELD_PAXION:
		case FIELD_FAXION:
			nData = 1;
			break;

		default:
			LogError("Error: unrecognized field type");
			exit(1);
			break;
	}

	switch (prec)
	{
		case FIELD_DOUBLE:
			fSize = sizeof(double)*nData;
			break;

		case FIELD_SINGLE:
			fSize = sizeof(float)*nData;
			break;

		default:
			LogError("Error: unrecognized precision");
			exit(1);
			break;
	}

	#ifdef	__AVX512F__
	LogMsg(VERB_NORMAL, "[sca] Using AVX-512 64 bytes alignment");
	mAlign = 64;
	#elif	defined(__AVX__) || defined(__AVX2__)
	LogMsg(VERB_NORMAL, "[sca] Using AVX 32 bytes alignment");
	mAlign = 32;
	#else
	LogMsg(VERB_NORMAL, "[sca] Using SSE 16 bytes alignment");
	mAlign = 16;
	#endif

	shift = mAlign/fSize;

	if (Nxy*fSize % mAlign)
	{
		LogError("Error: misaligned memory. Are you using an odd dimension?");
		exit(1);
	}
	LogMsg(VERB_NORMAL, "[sca] Allocating RAM for CPU ");

	LogMsg(VERB_NORMAL, "[sca] Number of points to be allocatted: Nxyz_g[m] %llu Nxyz_g_v [v] %llu Nxyz+Nxy[str] %llu", Nxyz_g, Nxyz_g_v, Nxyz+Nxy);
	const size_t	mBytes = Nxyz_g  * fSize;
	const size_t	vBytes = Nxyz_g_v* fSize;
	LogMsg(VERB_NORMAL, "[sca] Bytes to be allocatted: mBytes %.3e GB, vBytes %.3e GB, strBytes %.3e GB", mBytes/1e9, vBytes/1e9, (Nxyz+Nxy)/1e9);

	size_t totalCPU = 0;
	switch (fieldType)
	{
		case FIELD_SAXION:
		case FIELD_SX_RD:
			LogMsg(VERB_NORMAL, "[sca] allocating m, v (saxion)");
			alignAlloc ((void**) &m,   mAlign, mBytes);
			alignAlloc ((void**) &v,   mAlign, vBytes);
			trackAlloc ((void**) &str, Nxyz+Nxy);
			totalCPU += mBytes+vBytes+(Nxyz+Nxy);

			memset (m, 0, mBytes);
			memset (v, 0, vBytes);
			break;

		case FIELD_AXION_MOD:
		case FIELD_AX_MOD_RD:
		case FIELD_AXION:
		case FIELD_AX_RD:
		case FIELD_WKB:
			str = nullptr;
			//this allocates a slightly larger v to host FFTs in place
			LogMsg(VERB_NORMAL, "[sca] allocating m, v (axion, wkb)");
			alignAlloc ((void**) &m, mAlign, mBytes+vBytes);
			v = static_cast<void *>(static_cast<char *>(m) + mBytes );
			trackAlloc ((void**) &str, Nxyz);
			totalCPU += mBytes+vBytes+Nxyz;
			memset (m, 0, mBytes);
			memset (v, 0, vBytes);
			break;

		case FIELD_PAXION:
			LogMsg(VERB_NORMAL, "[sca] allocating m,v for Paxion");
			alignAlloc ((void**) &m,   mAlign, mBytes);
			alignAlloc ((void**) &v,   mAlign, mBytes);
			trackAlloc ((void**) &str, Nxyz);
			totalCPU += mBytes*2 + Nxyz;
			memset (m, 0, mBytes);
			memset (v, 0, mBytes);
			break;

		case FIELD_FAXION:
			LogMsg(VERB_NORMAL, "[sca] allocating theta, vheta, rho, vho, gra");
			alignAlloc ((void**) &m,   mAlign, mBytes); // will not compute grads
			alignAlloc ((void**) &v,   mAlign, mBytes); //
			alignAlloc ((void**) &rho, mAlign, mBytes);
			alignAlloc ((void**) &vho, mAlign, mBytes);
			alignAlloc ((void**) &g,   mAlign, 3*mBytes);
			trackAlloc ((void**) &str, Nxyz);
			totalCPU += mBytes*7+vBytes+Nxyz;

			memset (m, 0, mBytes);
			memset (v, 0, mBytes);
			memset (rho, 0, fSize*Nxyz_g);
			memset (vho, 0, fSize*Nxyz_g);
			memset (g, 0, 3*fSize*Nxyz_g);

			break;


		default:
			LogError("Error: unrecognized field type");
			exit(1);
			break;
	}

	/*	This MUST be revised, otherwise
		simulations can segfault after
		the transition to theta due to
		lack of memory. The difference
		is small (a ghost region), but
		it must be taken into account.	*/

	//  M2 issue ;; we always allocate a complex m2 in theta mode!
	//	EVEN IF WE DO NOT SPECIFY lowmem
	LogMsg(VERB_NORMAL, "[sca] Allocating RAM for m2 ");

	switch (fieldType)
	{
		case FIELD_SAXION:

			if (lowmem && lowmemGPU)
				m2 = nullptr;
			else {
				LogMsg(VERB_NORMAL, "[sca] allocating mBytes for m2");
				alignAlloc ((void**) &m2, mAlign, mBytes);
				memset (m2, 0, mBytes);
				totalCPU += mBytes;
			}
		
			break;

		case FIELD_AXION_MOD:
		case FIELD_AXION:
		case FIELD_FAXION:
		case FIELD_PAXION:
			if (!lowmemGPU){
				LogMsg(VERB_NORMAL, "[sca] allocating 2mBytes for m2");
				alignAlloc ((void**) &m2, mAlign, 2*mBytes);
				memset (m2, 0, Nxyz_g * 2 * fSize);
				totalCPU += mBytes*2;
			} else {
				LogMsg(VERB_NORMAL, "[sca] allocating mBytes for m2 [Experimental warning]");
				alignAlloc ((void**) &m2, mAlign, mBytes);
				memset (m2, 0, fSize*Nxyz_g);
				totalCPU += mBytes;
			}

			break;

		case FIELD_SX_RD:
		case FIELD_AX_MOD_RD:
		case FIELD_AX_RD:
		case FIELD_WKB:
			m2 = nullptr;
			break;

		default:
			LogError("Error: unrecognized field type");
			exit(1);
			break;
	}

	statusM2 = M2_DIRTY;

	if (gravityEnabled)
	{
		const size_t gravityBytes = Nxyz_g*precision;
		LogMsg(VERB_NORMAL, "[sca] allocating grav and grav_p (2 x %.3e GB)", gravityBytes/1.e9);
		alignAlloc((void **) &grav,   mAlign, gravityBytes);
		alignAlloc((void **) &grav_p, mAlign, gravityBytes);
		if (grav == nullptr || grav_p == nullptr)
		{
			LogError("Error: couldn't allocate %lu bytes per gravity field on host", gravityBytes);
			exit(1);
		}
		memset(grav,   0, gravityBytes);
		memset(grav_p, 0, gravityBytes);
		totalCPU += 2*gravityBytes;
	}

	if (m == nullptr)
	{
		LogError ("Error: couldn't allocate %lu bytes on host for the m field", mBytes);
		exit(1);
	}

	if (v == nullptr)
	{
		LogError ("Error: couldn't allocate %lu bytes on host for the v field", vBytes);
		exit(1);
	}

	if (str == nullptr && (fieldType & (FIELD_SAXION != 0)))
	{
		LogError ("Error: couldn't allocate %lu bytes on host for the string map", Nxyz+Nxy);
		exit(1);
	}

	// we need to update this TODO
	if (!lowmem)
	{
		if (m2 == nullptr)
		{
			LogError ("Error: couldn't allocate %lu bytes on host for the m2 field", mBytes);
			exit(1);
		}
	}





	LogMsg(VERB_NORMAL, "[sca] allocating z, R");
	alignAlloc ((void **) &z, mAlign, mAlign);
	alignAlloc ((void **) &R, mAlign, mAlign);

	if (z == nullptr)
	{
		LogError ("Error: couldn't allocate %d bytes on host for the z field", sizeof(double));
		exit(1);
	}

	if (R == nullptr)
	{
		LogError ("Error: couldn't allocate %d bytes on host for the z field", sizeof(double));
		exit(1);
	}

	/* Note the big difference zI is an obsolete parameter FIX ME */
	*z = cm->ICData().zi;
	*R = 1.0;
	updateR();

	LogFlush();

	/* GPU allocation */

	size_t totalGPU = 0;
	if (device == DEV_GPU)
	{
		LogMsg(VERB_NORMAL, "[sca] Allocating RAM in the GPU");

#ifndef	USE_GPU
		LogError ("Error: gpu support not built\n");
		exit   (1);
#else
		if (fieldType == FIELD_SAXION) {
			LogMsg(VERB_NORMAL, "[sca] GPU (saxion) allocating m, %.2e Gbytes",mBytes/1.e9);
			if (cudaMalloc(&m_d,  mBytes) != cudaSuccess)
			{
				LogError ("Error: couldn't allocate %lu bytes for the gpu field m", mBytes);
				exit(1);
			}
			totalGPU += mBytes;
			LogMsg(VERB_NORMAL, "[sca] GPU (saxion) allocating v, %.2e Gbytes",vBytes/1.e9);
			if (cudaMalloc(&v_d,  vBytes) != cudaSuccess)
			{
				LogError ("Error: couldn't allocate %lu bytes for the gpu field v", vBytes);
				exit(1);
			}
			totalGPU += vBytes;
		} else {
			LogMsg(VERB_NORMAL, "[sca] GPU (axion) allocating m & v, %.2e Gbytes",2*mBytes/1.e9);
			if (cudaMalloc(&m_d, 2*mBytes) != cudaSuccess)
			{
				LogError ("Error: couldn't allocate %lu bytes for the gpu field m", mBytes);
				exit(1);
			}
			totalGPU += 2*mBytes;
			v_d = static_cast<void *>(static_cast<char *>(m_d) + fSize*Nxyz_g);
		}

		// IN SAXION MODE, WE HAVE LOWMEM GPU AND WE CAN AVOID THIS M2 FIELD!
		if (!lowmemGPU)
		{
			LogMsg(VERB_NORMAL, "[sca] GPU allocating m2 [only %.2e Gbytes, handicapped m2!]",mBytes/1.0e9);
			if (cudaMalloc(&m2_d, mBytes) != cudaSuccess)
			{
				LogError ("Error: couldn't allocate %lu bytes for the gpu field m2", mBytes);
				exit(1);
			}
			totalGPU += mBytes;
		}

		if (gravityEnabled)
		{
			const size_t gravityBytes = Nxyz_g*precision;
			LogMsg(VERB_NORMAL, "[sca] GPU allocating grav and grav_p (2 x %.2e Gbytes)",
			       gravityBytes/1.e9);
			if (cudaMalloc(&grav_d, gravityBytes) != cudaSuccess ||
			    cudaMalloc(&grav_p_d, gravityBytes) != cudaSuccess)
			{
				LogError("Error: couldn't allocate gravity fields on the GPU");
				exit(1);
			}
			cudaMemset(grav_d, 0, gravityBytes);
			cudaMemset(grav_p_d, 0, gravityBytes);
			totalGPU += 2*gravityBytes;
		}

		/* The stencil is immutable during propagation.  Keep one copy owned by
		 * the Scalar instead of allocating and copying it in every GPU kick. */
		const size_t coefficientBytes = lap*precision;
		if (coefficientBytes != 0)
		{
			if (cudaMalloc(&co_d, coefficientBytes) != cudaSuccess)
			{
				LogError("Error: couldn't allocate %lu bytes for GPU Laplacian coefficients",
				         coefficientBytes);
				exit(1);
			}
			if (precision == FIELD_DOUBLE)
				cudaMemcpy(co_d, co.data(), coefficientBytes, cudaMemcpyHostToDevice);
			else
			{
				std::vector<float> coefficients(lap);
				std::transform(co.begin(), co.end(), coefficients.begin(),
				               [](double value) { return static_cast<float>(value); });
				cudaMemcpy(co_d, coefficients.data(), coefficientBytes, cudaMemcpyHostToDevice);
			}
			totalGPU += coefficientBytes;
		}

		if ((sStreams = malloc(sizeof(cudaStream_t)*3)) == NULL)
		{
			LogError ("Error: couldn't allocate %lu bytes on host for the gpu streams", sizeof(cudaStream_t)*3);
			exit(1);
		}

		cudaStreamCreate(&((cudaStream_t *)sStreams)[0]);
		cudaStreamCreate(&((cudaStream_t *)sStreams)[1]);
		cudaStreamCreate(&((cudaStream_t *)sStreams)[2]);
#endif
	}

	LogMsg(VERB_NORMAL, "[sca] TOTAL RAM ALLOCATED:  %.3e GB (CPU) and %.3e GB (GPU)",totalCPU/1e9,totalGPU/1e9);


	prof.stop();
	prof.add(std::string("Init Allocation"), 0.0, 0.0);

	// if(0)
	{
		LogMsg(VERB_NORMAL, "[sca] Initialise FFT plans");LogFlush();
		/*	WKB fields won't trigger configuration read or FFT initialization	*/
		if (fieldType != FIELD_WKB && !(fieldType & FIELD_REDUCED)) {
			prof.start();
			AxionFFT::initFFT(prec);

			/* For spectra, reducer, genConf */
			if(0)
			AxionFFT::initPlan (this, FFT_PSPEC_AX,  FFT_FWDBCK, "pSpecAx");

			if(0)
			if (fieldType == FIELD_SAXION) {
				if (!lowmem) {
					AxionFFT::initPlan (this, FFT_SPSX,       FFT_FWDBCK,     "SpSx");
					AxionFFT::initPlan (this, FFT_RDSX_V,     FFT_FWDBCK,    "RdSxV");
				}
			}

			/* If spectral initSpectral plans
			at the moment this is always done which avoids some issues
			when reading configurations without the explicit flag */
			// AxionFFT::initPlan (this, FFT_SPSX,       FFT_FWDBCK,     "SpSx");

			/* If fspectral initSpectral plans*/
			if (fpectral) {
				LogMsg(VERB_NORMAL,"Initialising fspectral plans");
				// Saxion m inplace
				AxionFFT::initPlan (this, FFT_CtoC_MtoM,   FFT_FWDBCK, "C2CM2M");
				// Saxion v inplace
				AxionFFT::initPlan (this, FFT_CtoC_VtoV,   FFT_FWDBCK, "C2CV2V");
				AxionFFT::initPlan (this, FFT_CtoC_M2toM2, FFT_FWDBCK, "C2CM22M2");
				AxionFFT::initPlan (this, FFT_CtoC_M2toM,  FFT_FWDBCK, "C2CM22M");
				// Axion m/v inplace and m2/m
				// for WKB? for fspectral axion
				AxionFFT::initPlan (this, FFT_RtoC_MtoM_WKB,  FFT_FWDBCK, "R2CM2M");
				AxionFFT::initPlan (this, FFT_RtoC_VtoV_WKB,  FFT_FWDBCK, "R2CV2V");
				AxionFFT::initPlan (this, FFT_RtoC_M2toM,     FFT_FWDBCK, "R2CM22M");
				AxionFFT::initPlan (this, FFT_RtoC_M2toV,     FFT_FWDBCK, "R2CM22V");
			}
			prof.stop();
			prof.add(std::string("Init FFT"), 0.0, 0.0);
		}
	} // end init FFT


			/*	If present, read fileName	*/

	ConfType cType = cm->ICData().cType;
	if (cType == CONF_NONE) {

		LogMsg (VERB_HIGH, "No configuration selected. Hope we are reading from a file...");

		if (fIndex == -1) {
			LogError ("Error: neither file nor initial configuration specified");
			exit(2);
		}
	}
	else
	{
		genConf (cm, this);
	}


	LogMsg(VERB_NORMAL, "[sca] Scalar Field built");LogFlush();

	// Adaptive time stepping stuff

#ifdef USE_2DCYL
	kmax = 3.1416*1.41*Nx/bckgnd->PhysSize();
	LogMsg(VERB_NORMAL, "[sca] kmax %.3e",kmax); LogFlush();
#else
	kmax = std::sqrt ((double) (2*Nxy+Tz*Tz));
	kmax = 6.283185307179586*kmax/bckgnd->PhysSize();
#endif
	_adaptive_time_next_eval = 0; // next dt evaluation will trigger 
	_adaptive_time_dct = 1.0e30;

	LogMsg(VERB_NORMAL, "[sca] kmax %.3e",kmax);LogFlush();

}

// END SCALAR

	Scalar::~Scalar()
{
	commSync();
	LogMsg (VERB_NORMAL, "Rank %d Calling destructor...",commRank());

	/* FFTW plans, especially MPI transpose plans, retain the field pointers
	 * used at planning time.  Destroy them before releasing m/m2 storage. */
	if ((fieldType & FIELD_REDUCED) == false) {
		LogMsg(VERB_HIGH, "Rank %d destroying FFT plans before field buffers", commRank());
		AxionFFT::closeFFT();
	}

	bckgnd = nullptr;

	if (m != nullptr)
		trackFree(m);
//printf("%d 1 FType %d\n",commRank(),fieldType);fflush(stdout);commSync();

	if (v != nullptr && (fieldType & FIELD_SAXION))
		trackFree(v);

//printf("%d 2\n",commRank());fflush(stdout);commSync();

	if (m2 != nullptr)
		trackFree(m2);
//printf("%d 3\n",commRank());fflush(stdout);commSync();

	if (grav != nullptr)
		trackFree(grav);

	if (grav_p != nullptr)
		trackFree(grav_p);


	if (str != nullptr)
		trackFree(str);

//printf("%d 4\n",commRank());fflush(stdout);commSync();

	if (z != nullptr)
		trackFree((void *) z);

//printf("%d 5\n",commRank());fflush(stdout);commSync();

	if (R != nullptr)
		trackFree((void *) R);
//printf("%d 6\n",commRank());fflush(stdout);commSync();

if (m_a != nullptr)
	trackFree((void *) m_a);
if (v_a != nullptr)
		trackFree((void *) v_a);
if (m2_a != nullptr)
	trackFree((void *) m2_a);
if (g_a != nullptr)
	trackFree((void *) g_a);
if (k_a != nullptr)
	trackFree((void *) k_a);
if (k2_a != nullptr)
	trackFree((void *) k2_a);

	if (device == DEV_GPU)
	{
		#ifndef	USE_GPU
			LogError ("Error: gpu support not built");
			exit   (1);
		#else
			if (m_a_d != nullptr) cudaFree(m_a_d);
			if (v_a_d != nullptr) cudaFree(v_a_d);
			if (m2_a_d != nullptr) cudaFree(m2_a_d);
			if (k_a_d != nullptr) cudaFree(k_a_d);
			if (k2_a_d != nullptr) cudaFree(k2_a_d);
			if (g_a_d != nullptr) cudaFree(g_a_d);
			if (m_d != nullptr)
				cudaFree(m_d);

//printf("%d 7\n",commRank());fflush(stdout);commSync();

			if (v_d != nullptr)
				cudaFree(v_d);

//printf("%d 7\n",commRank());commSync();

			if (m2_d != nullptr)
				cudaFree(m2_d);

			if (grav_d != nullptr)
				cudaFree(grav_d);

			if (grav_p_d != nullptr)
				cudaFree(grav_p_d);

			if (co_d != nullptr)
				cudaFree(co_d);
//printf("%d 8\n",commRank());fflush(stdout);commSync();

			cudaStreamDestroy(((cudaStream_t *)sStreams)[2]);
			cudaStreamDestroy(((cudaStream_t *)sStreams)[1]);
			cudaStreamDestroy(((cudaStream_t *)sStreams)[0]);

			if (sStreams != nullptr)
				free(sStreams);
		#endif
	}

//printf("%d 9\n",commRank());fflush(stdout);commSync();

}

void	Scalar::transferDev(FieldIndex fIdx)	// Transfers only the internal volume
{
	size_t Gc = Ng*Nxy*fSize;        // Number of chars of the ghost region
	size_t Tc = Nxyz*fSize;			// Number of chars to transfer

	if (device == DEV_GPU)
	{
		#ifndef	USE_GPU
			LogError ("Error: gpu support not built");
			exit   (1);
		#else
			LogMsg(VERB_HIGH,"[sca] Transfering to device %d (M/V/MV=%d,%d,%d) cMDTH %lu ",fIdx,FIELD_M,FIELD_V,FIELD_MV,cudaMemcpyHostToDevice);
			if (Folded())
			{
				Folder munge(this);
				munge(UNFOLD_ALL);
			}
			if (fIdx & FIELD_M)
				cudaMemcpy((((char *) m_d) + Gc), (((char *) m) + Gc),  Tc, cudaMemcpyHostToDevice);

			if (fIdx & FIELD_V){
			if (fieldType == FIELD_PAXION)
				cudaMemcpy((((char *) v_d) + Gc), (((char *) v) + Gc),  Tc, cudaMemcpyHostToDevice);
			else
				cudaMemcpy(v_d, v,  Tc, cudaMemcpyHostToDevice);
			}

			if ((fIdx & FIELD_M2) && (!lowmem))
				cudaMemcpy((((char *) m2_d) + Gc), (((char *) m2) + Gc),  Tc, cudaMemcpyHostToDevice);

			/* Transfers are infrequent synchronization points.  Report a failed
			 * copy here instead of attributing it to a later kernel or measurement. */
			CudaCheckError();
		#endif
	}
}

void	Scalar::transferCpu(FieldIndex fIdx)	// Copies all the array to the CPU
{

	size_t Tc  = Nxyz_g*fSize;              // Number of chars to transfer
	size_t Tvc = Nxy*(Nz+2*Ng_v)*fSize;     // Number of chars to transfer

	if (device == DEV_GPU)
	{
		#ifndef	USE_GPU
			LogError ("Error: gpu support not built");
			exit   (1);
		#else
			LogMsg(VERB_HIGH,"[sca] Transferring to CPU %d (M/V/MV=%d,%d,%d) cMDTH %lu ",fIdx,FIELD_M,FIELD_V,FIELD_MV,cudaMemcpyDeviceToHost);
			if (fIdx & FIELD_M)
				cudaMemcpy(m,  m_d,  Tc, cudaMemcpyDeviceToHost);

			if (fIdx & FIELD_V){
				cudaMemcpy(v,  v_d,  Tvc, cudaMemcpyDeviceToHost);
				LogMsg(VERB_HIGH,"[sca] v transferred %p to %p (%zu bytes)",v_d,v,Tvc);
			}
			if ((fIdx & FIELD_M2) && (!lowmem))
				cudaMemcpy(m2, m2_d, Tc, cudaMemcpyDeviceToHost);

			CudaCheckError();
		#endif
	}
}

void Scalar::transferGravityDev()
{
	if (!gravityEnabled || device != DEV_GPU)
		return;
#ifndef USE_GPU
	LogError("Error: gpu support not built");
	exit(1);
#else
	const size_t gravityBytes = Nxyz_g*precision;
	cudaMemcpy(grav_d, grav, gravityBytes, cudaMemcpyHostToDevice);
	cudaMemcpy(grav_p_d, grav_p, gravityBytes, cudaMemcpyHostToDevice);
	CudaCheckError();
#endif
}

void Scalar::transferGravityCpu()
{
	if (!gravityEnabled || device != DEV_GPU)
		return;
#ifndef USE_GPU
	LogError("Error: gpu support not built");
	exit(1);
#else
	const size_t gravityBytes = Nxyz_g*precision;
	cudaMemcpy(grav, grav_d, gravityBytes, cudaMemcpyDeviceToHost);
	cudaMemcpy(grav_p, grav_p_d, gravityBytes, cudaMemcpyDeviceToHost);
	CudaCheckError();
#endif
}

void	Scalar::recallGhosts(FieldIndex fIdx)		// Copy to the Cpu the slices of the Gpu that are to be exchanged
{
	size_t Gc  = Ng*Nxy*fSize;           // Number of chars of the ghost region
	                                    // The same than the chars we have to transfer
	size_t Tc  = Nxyz*fSize;              // Number of chars of the total physical unghosted array

	if (device == DEV_GPU)
	{
		#ifndef	USE_GPU
			LogError ("Error: gpu support not built");
			exit   (1);
		#else
			if (fIdx & FIELD_M) {
				cudaMemcpyAsync(static_cast<char *> (m) + Gc, static_cast<char *> (m_d) + Gc, Gc, cudaMemcpyDeviceToHost, ((cudaStream_t *)sStreams)[0]);
				cudaMemcpyAsync(static_cast<char *> (m) + Tc, static_cast<char *> (m_d) + Tc, Gc, cudaMemcpyDeviceToHost, ((cudaStream_t *)sStreams)[1]);
			} 
			if (fIdx & FIELD_V) { // useful for PAXION mode
				cudaMemcpyAsync(static_cast<char *> (v) + Gc, static_cast<char *> (v_d) + Gc, Gc, cudaMemcpyDeviceToHost, ((cudaStream_t *)sStreams)[0]);
				cudaMemcpyAsync(static_cast<char *> (v) + Tc, static_cast<char *> (v_d) + Tc, Gc, cudaMemcpyDeviceToHost, ((cudaStream_t *)sStreams)[1]);
			} 
			if (fIdx & FIELD_M2) {
				cudaMemcpyAsync(static_cast<char *> (m2) + Gc, static_cast<char *> (m2_d) + Gc, Gc, cudaMemcpyDeviceToHost, ((cudaStream_t *)sStreams)[0]);
				cudaMemcpyAsync(static_cast<char *> (m2) + Tc, static_cast<char *> (m2_d) + Tc, Gc, cudaMemcpyDeviceToHost, ((cudaStream_t *)sStreams)[1]);
			}

			cudaStreamSynchronize(((cudaStream_t *)sStreams)[0]);
			cudaStreamSynchronize(((cudaStream_t *)sStreams)[1]);
		#endif
	}
}

void	Scalar::transferGhosts(FieldIndex fIdx)	// Copy to the GPU the slices of the CPU that HAVE BEEN UPDATED
{
	size_t Gc  = Ng*Nxy*fSize;           // Number of chars of the ghost region
																			// The same than the chars we have to transfer
	size_t Tc  = Nxyz*fSize;              // Number of chars of the total physical unghosted array
	size_t Lc  = Gc+Tc;                 // Number of chars before the lastghost region (1 ghost region+physical vol)
	if (device == DEV_GPU)
	{
		#ifndef	USE_GPU
			LogError ("Error: gpu support not built");
			exit   (1);
		#else
			if (fIdx & FIELD_M) {
				cudaMemcpyAsync(static_cast<char *> (m_d),       static_cast<char *> (m),      Gc, cudaMemcpyHostToDevice, ((cudaStream_t *)sStreams)[0]);
				cudaMemcpyAsync(static_cast<char *> (m_d)  + Lc, static_cast<char *> (m) + Lc, Gc, cudaMemcpyHostToDevice, ((cudaStream_t *)sStreams)[1]);
			} 
			if (fIdx & FIELD_V) { // for paxion evolution
				cudaMemcpyAsync(static_cast<char *> (v_d),      static_cast<char *> (v),     Gc, cudaMemcpyHostToDevice, ((cudaStream_t *)sStreams)[0]);
				cudaMemcpyAsync(static_cast<char *> (v_d) + Lc, static_cast<char *> (v)+ Lc, Gc, cudaMemcpyHostToDevice, ((cudaStream_t *)sStreams)[1]);
			}
			if (fIdx & FIELD_M2) {
				cudaMemcpyAsync(static_cast<char *> (m2_d),      static_cast<char *> (m2),     Gc, cudaMemcpyHostToDevice, ((cudaStream_t *)sStreams)[0]);
				cudaMemcpyAsync(static_cast<char *> (m2_d) + Lc, static_cast<char *> (m2)+ Lc, Gc, cudaMemcpyHostToDevice, ((cudaStream_t *)sStreams)[1]);
			}

			cudaStreamSynchronize(((cudaStream_t *)sStreams)[0]);
			cudaStreamSynchronize(((cudaStream_t *)sStreams)[1]);
		#endif
	}
}

void	Scalar::sendGeneral(CommOperation opComm, size_t count, MPI_Datatype dataType, void* sendBufferB, void* receiveBufferF, void* sendBufferF, void* receiveBufferB)
{
	/* Sends, receives, waits, etc... up to two buffers between ranks
	sendBufferB: pointer to buffer to be sent backwards (0->R-1,1->0,2->1,etc.)
	receBufferF: pointer to buffer to be received FROM forward rank (in 0 from 1, in 1 from 2, etc..)

	sendBufferF: pointer to buffer to be sent forwards  (0->1,1->2,etc.)
	receBufferB: pointer to buffer to be received FROM backwards rank (in 0 from R-1, in 1 from 0, etc..)

	if sendBufferB==receBufferF we deactivate this exchange
	if sendBufferF==receBufferB we deactivate this exchange
	*/
	bool sendB = false;
	bool sendF = false;

	if (sendBufferB != receiveBufferF)
		sendB = true;
	if (sendBufferF != receiveBufferB)
		sendF = true;

	static const int rank = commRank();
	static const int fwdNeig = (rank + 1) % nSplit;
	static const int bckNeig = (rank - 1 + nSplit) % nSplit;

	/* Calculate chunks to comply with INT_MAX in MPI */
	const size_t MAX_CHUNK  = 2147483584;
	int sizeDataType;
	MPI_Type_size(dataType,&sizeDataType);
	const size_t countBytes = count*sizeDataType;
	const size_t nchunks    = (countBytes % MAX_CHUNK == 0) ? countBytes/MAX_CHUNK : 1 + (countBytes/MAX_CHUNK);
	int lastchunk     = (countBytes - (nchunks-1)*MAX_CHUNK); // if lastchunk = 0 it won't be used

	/* Assign receive buffers to the right parts of m, v */
	LogMsg(VERB_HIGH,    "[sca] Called send General (COMM %d)",opComm);
	LogMsg(VERB_PARANOID,"[sca] count %lu sizeof(MPIDATA) %d countBytes %lu, MAX_CHUNK %lu, #chunks %lu lastchunk %d", count, sizeDataType, countBytes, MAX_CHUNK, nchunks, lastchunk);
	LogFlush();

	if (nchunks > NMPICHUNK){
		LogError("Number of ghost chunks %d larger than precompiled maximum %d. Change NMPICHUNK in scalarField.cpp and recompile again!", nchunks, NMPICHUNK);
		exit(0);
	}

	int sendBytes[nchunks];
	/* Initialises ALL 4 request-arrays
	I am not sure if different calls will overwrite
	please use only 1 call at a time */
	static MPI_Request reqSendBck[NMPICHUNK], reqRecvFwd[NMPICHUNK];
	static MPI_Request reqSendFwd[NMPICHUNK], reqRecvBck[NMPICHUNK];
	void *sGhostBck[nchunks], *rGhostFwd[nchunks];
	void *sGhostFwd[nchunks], *rGhostBck[nchunks];

	for (int n = 0; n < nchunks; n++)
	{
		sendBytes[n] = (int) MAX_CHUNK;
		if (n == nchunks-1 && lastchunk > 0)
			sendBytes[n] = lastchunk;

		if (sendB) {
		sGhostBck[n] = static_cast<void *> (static_cast<char *> (sendBufferB)    + n*MAX_CHUNK );
		rGhostFwd[n] = static_cast<void *> (static_cast<char *> (receiveBufferF) + n*MAX_CHUNK );
		}

		if (sendF) {
		sGhostFwd[n] = static_cast<void *> (static_cast<char *> (sendBufferF)    + n*MAX_CHUNK );
		rGhostBck[n] = static_cast<void *> (static_cast<char *> (receiveBufferB) + n*MAX_CHUNK );
		}

		LogMsg(VERB_PARANOID,"[sca] n = %d size %d %p %p %p %p", n, sendBytes[n], sGhostBck[n], sGhostFwd[n], rGhostBck[n], rGhostFwd[n]);
	}

	switch	(opComm)
	{
		case	COMM_SEND:
LogMsg(VERB_PARANOID,"[COMM_TESTS] SEND");
			for (int n=0; n<nchunks ;n++) {
				if (sendB)
					MPI_Send_init(sGhostBck[n], sendBytes[n], MPI_BYTE, bckNeig, 2*rank+1, MPI_COMM_WORLD, &(reqSendBck[n]));
				if (sendF)
					MPI_Send_init(sGhostFwd[n], sendBytes[n], MPI_BYTE, fwdNeig, 2*rank,   MPI_COMM_WORLD, &(reqSendFwd[n]));
			}
			for (int n=0; n<nchunks ;n++) {
				if (sendB)
					MPI_Start(&reqSendBck[n]);
				if (sendF)
					MPI_Start(&reqSendFwd[n]);
			}
			break;

		case	COMM_RECV:
LogMsg(VERB_PARANOID,"[COMM_TESTS] RECV");
			for (int n=0; n<nchunks ;n++) {
				if (sendB)
					MPI_Recv_init(rGhostFwd[n], sendBytes[n], MPI_BYTE, fwdNeig, 2*fwdNeig+1, MPI_COMM_WORLD, &(reqRecvFwd[n]));
				if (sendF)
					MPI_Recv_init(rGhostBck[n], sendBytes[n], MPI_BYTE, bckNeig, 2*bckNeig,   MPI_COMM_WORLD, &(reqRecvBck[n]));
			}
			for (int n=0; n<nchunks ;n++) {
				if (sendB)
					MPI_Start(&reqRecvFwd[n]);
				if (sendF)
					MPI_Start(&reqRecvBck[n]);
			}
			break;

		case	COMM_SDRV:
			LogMsg(VERB_PARANOID,"[COMM_TESTS] SDRV");
			for (int n=0; n<nchunks ;n++) {
				if (sendB) {
					MPI_Send_init(sGhostBck[n], sendBytes[n], MPI_BYTE, bckNeig, 2*rank+1,    MPI_COMM_WORLD, &(reqSendBck[n]));
					MPI_Recv_init(rGhostFwd[n], sendBytes[n], MPI_BYTE, fwdNeig, 2*fwdNeig+1, MPI_COMM_WORLD, &(reqRecvFwd[n]));
				}
				if (sendF){
					MPI_Send_init(sGhostFwd[n], sendBytes[n], MPI_BYTE, fwdNeig, 2*rank,      MPI_COMM_WORLD, &(reqSendFwd[n]));
					MPI_Recv_init(rGhostBck[n], sendBytes[n], MPI_BYTE, bckNeig, 2*bckNeig,   MPI_COMM_WORLD, &(reqRecvBck[n]));
				}
			}
			for (int n=0; n<nchunks ;n++) {
				if (sendB){
					MPI_Start(&(reqSendBck[n]));
					MPI_Start(&(reqRecvFwd[n]));
				}
				if (sendF){
					MPI_Start(&(reqSendFwd[n]));
					MPI_Start(&(reqRecvBck[n]));
				}
			}
			LogMsg(VERB_PARANOID,"[COMM_TESTS] SDRV Done");LogFlush();
			break;


	case	COMM_WAIT:
// LogMsg(VERB_PARANOID,"[COMM_TESTS] WAIT");
		for (int n=0; n<nchunks ;n++) {
			if (sendB){
				MPI_Wait(&(reqSendBck[n]), MPI_STATUS_IGNORE);
				MPI_Wait(&(reqRecvFwd[n]), MPI_STATUS_IGNORE);
			}
			if (sendF){
				MPI_Wait(&(reqSendFwd[n]), MPI_STATUS_IGNORE);
				MPI_Wait(&(reqRecvBck[n]), MPI_STATUS_IGNORE);
			}
		}
		for (int n=0; n<nchunks ;n++) {
			if (sendB){
				MPI_Request_free(&(reqSendBck[n]));
				MPI_Request_free(&(reqRecvFwd[n]));
			}
			if (sendF){
				MPI_Request_free(&(reqSendFwd[n]));
				MPI_Request_free(&(reqRecvBck[n]));
			}
		}
// LogMsg(VERB_PARANOID,"[COMM_TESTS] FREE");

		break;
	}
}

void	Scalar::sendGhosts2(FieldIndex fIdx, CommOperation opComm, int ng)
{
	/* Exchange ghosts
	by default ng = Ng */
	int rNg = (ng == -1) ? Ng : ng;
	if (rNg > Ng){
		LogError("too many ghost slices requested to be exhanged! ng %d > Ng = %d. Only Ng will be exchanged!",ng,Ng);
		rNg = Ng;
	}

	const size_t ghostBytes = rNg*Nxy*fSize;
	LogMsg(VERB_PARANOID,"[sca] sendGhosts2 ghostBytes %lu GByte %e",ghostBytes,ghostBytes/1.e9);

	void *sB, *rF, *sF, *rB;
	if (fIdx == FIELD_M){
		sB = mStart();
		rF = mBackGhost(); // slice after m
		sF = static_cast<void *> (static_cast<char *> (mStart()) +fSize*Nxyz-ghostBytes);
		rB = mFrontGhost() + (Ng-rNg)*Nxy*fSize;  // mCpu
	} else {
		if (fIdx & FIELD_V) {
			sB = vStart();
			rF = vBackGhost(); // slice after m
			sF = static_cast<void *> (static_cast<char *> (vStart()) +fSize*Nxyz-ghostBytes);
			rB = vFrontGhost() + (Ng-rNg)*Nxy*fSize;  // mCpu
		} else {
			sB = m2Start();
			rF = m2BackGhost(); // slice after m
			sF = static_cast<void *> (static_cast<char *> (m2Start()) +fSize*Nxyz-ghostBytes);
			rB = m2FrontGhost() + (Ng-rNg)*Nxy*fSize;  // mCpu
		}
	}
	Scalar::sendGeneral(opComm, ghostBytes, MPI_BYTE, sB, rF, sF, rB);

	if (opComm == COMM_WAIT){
	#ifdef USE_2DCYL
	#ifdef USE_GPU
			if (device == DEV_GPU)
				ghostcylindricalpatch(fIdx);
	#endif
	#endif
	}
}

void Scalar::exchangeGravityGhosts(bool momentum)
{
	if (!gravityEnabled)
	{
		LogError("Error: gravity ghost exchange requested without gravity fields");
		return;
	}

	const size_t ghostBytes = Ng*Nxy*precision;
	void *field = momentum ? grav_p : grav;

#ifdef USE_GPU
	void *deviceField = momentum ? grav_p_d : grav_d;
	if (device == DEV_GPU)
	{
		const size_t physicalBytes = Nxyz*precision;
		cudaMemcpyAsync(static_cast<char *>(field) + ghostBytes,
		                static_cast<char *>(deviceField) + ghostBytes,
		                ghostBytes, cudaMemcpyDeviceToHost,
		                ((cudaStream_t *)sStreams)[0]);
		cudaMemcpyAsync(static_cast<char *>(field) + physicalBytes,
		                static_cast<char *>(deviceField) + physicalBytes,
		                ghostBytes, cudaMemcpyDeviceToHost,
		                ((cudaStream_t *)sStreams)[1]);
		cudaStreamSynchronize(((cudaStream_t *)sStreams)[0]);
		cudaStreamSynchronize(((cudaStream_t *)sStreams)[1]);
	}
#endif
	void *start = static_cast<void *>(static_cast<char *>(field) + ghostBytes);
	void *backGhost = static_cast<void *>(static_cast<char *>(start) + precision*Nxyz);
	void *frontSend = static_cast<void *>(static_cast<char *>(start) + precision*Nxyz - ghostBytes);

	sendGeneral(COMM_SDRV, ghostBytes, MPI_BYTE,
	            start, backGhost, frontSend, field);
	sendGeneral(COMM_WAIT, ghostBytes, MPI_BYTE,
	            start, backGhost, frontSend, field);

#ifdef USE_GPU
	if (device == DEV_GPU)
	{
		const size_t lastGhostOffset = ghostBytes + Nxyz*precision;
		cudaMemcpyAsync(deviceField, field, ghostBytes, cudaMemcpyHostToDevice,
		                ((cudaStream_t *)sStreams)[0]);
		cudaMemcpyAsync(static_cast<char *>(deviceField) + lastGhostOffset,
		                static_cast<char *>(field) + lastGhostOffset,
		                ghostBytes, cudaMemcpyHostToDevice,
		                ((cudaStream_t *)sStreams)[1]);
		cudaStreamSynchronize(((cudaStream_t *)sStreams)[0]);
		cudaStreamSynchronize(((cudaStream_t *)sStreams)[1]);
	}
#endif
}

void	Scalar::sendGhosts(FieldIndex fIdx, CommOperation opComm)
{
	static const int rank = commRank();
	static const int fwdNeig = (rank + 1) % nSplit;
	static const int bckNeig = (rank - 1 + nSplit) % nSplit;

	/* If ghostbytes > INT_MAX split the communication */
	// const size_t MAX_CHUNK  = 2147483648;
	// OJO this is NOT 2^31! is the maximum multiple of 64 below 2^31
	const size_t MAX_CHUNK  = 2147483584;
	const size_t ghostBytes = Ng*Nxy*fSize;
	size_t nchunks    = 1 + (ghostBytes/MAX_CHUNK);
	int lastchunk     = (ghostBytes - (nchunks-1)*MAX_CHUNK);

	/* Assign receive buffers to the right parts of m, v */
	LogMsg(VERB_HIGH,"[sca] Called send Ghosts (COMM %d)",opComm);
	LogMsg(VERB_PARANOID,"[sca] #Ghost regions Ng = %d, ghostBytes %lu, MAX_CHUNK %lu, #chunks %lu lastchunk %d", Ng, ghostBytes, MAX_CHUNK, nchunks, lastchunk);
	LogFlush();

	if (nchunks > NMPICHUNK){
		LogError("Number of ghost chunks %d larger than precompiled maximum %d. Change NMPICHUNK in scalarField.cpp and recompile again!", nchunks, NMPICHUNK);
		exit(0);
	}


	int sendBytes[nchunks];
	static MPI_Request rSendFwd[NMPICHUNK],  rSendBck[NMPICHUNK],   rRecvFwd[NMPICHUNK],   rRecvBck[NMPICHUNK];	// For non-blocking MPI Comms
	void      *sGhostBck[nchunks], *sGhostFwd[nchunks], *rGhostBck[nchunks], *rGhostFwd[nchunks];

	for (int n = 0; n < nchunks; n++)
	{
		sendBytes[n] = (int) MAX_CHUNK;
		if (n == nchunks-1)
			sendBytes[n] = lastchunk;

		if (fIdx & FIELD_M)
		{
				sGhostBck[n] = static_cast<void *> (static_cast<char *> (mStart())     + n*MAX_CHUNK                         );                       //slice to be send back
				sGhostFwd[n] = static_cast<void *> (static_cast<char *> (mStart())     + n*MAX_CHUNK + fSize*Nxyz-ghostBytes   ); //slice to be send forw
				rGhostBck[n] = static_cast<void *> (static_cast<char *> (mFrontGhost())+ n*MAX_CHUNK + fSize*Ng*Nxy-ghostBytes);       //reception point
				rGhostFwd[n] = static_cast<void *> (static_cast<char *> (mBackGhost()) + n*MAX_CHUNK + fSize*Ng*Nxy-ghostBytes);        //reception point
		}
		else
		{
			if (fIdx & FIELD_V)
			{
					sGhostBck[n] = static_cast<void *> (static_cast<char *> (vStart())      + n*MAX_CHUNK                          );//slice to be send back
					sGhostFwd[n] = static_cast<void *> (static_cast<char *> (vStart())      + n*MAX_CHUNK + fSize*Nxyz-ghostBytes    );					//slice to be send forw
					rGhostBck[n] = static_cast<void *> (static_cast<char *> (vFrontGhost()) + n*MAX_CHUNK + fSize*Ng*Nxy-ghostBytes );	//reception point
					rGhostFwd[n] = static_cast<void *> (static_cast<char *> (vBackGhost())  + n*MAX_CHUNK + fSize*Ng*Nxy-ghostBytes );	//reception point
			} else {
					sGhostBck[n] = static_cast<void *> (static_cast<char *> (m2Start())      + n*MAX_CHUNK) ;
					sGhostFwd[n] = static_cast<void *> (static_cast<char *> (m2Start())      + n*MAX_CHUNK + fSize*Nxyz-ghostBytes);
					rGhostBck[n] = static_cast<void *> (static_cast<char *> (m2FrontGhost()) + n*MAX_CHUNK + fSize*Ng*Nxy-ghostBytes);		//reception point
					rGhostFwd[n] = static_cast<void *> (static_cast<char *> (m2BackGhost())  + n*MAX_CHUNK + fSize*Ng*Nxy-ghostBytes);	//reception point
			}
		}
		LogMsg(VERB_PARANOID,"[sca] n = %d size %d %p %p %p %p", n, sendBytes[n], sGhostBck[n], sGhostFwd[n], rGhostBck[n], rGhostFwd[n]);
	}

	switch	(opComm)
	{
		case	COMM_SEND:
// LogMsg(VERB_PARANOID,"[COMM_TESTS] SEND");
			for (int n=0; n<nchunks ;n++) {
				MPI_Send_init(sGhostFwd[n], sendBytes[n], MPI_BYTE, fwdNeig, 2*rank,   MPI_COMM_WORLD, &(rSendFwd[n]));
				MPI_Send_init(sGhostBck[n], sendBytes[n], MPI_BYTE, bckNeig, 2*rank+1, MPI_COMM_WORLD, &(rSendBck[n]));
			}
			for (int n=0; n<nchunks ;n++) {
				MPI_Start(&rSendFwd[n]);
				MPI_Start(&rSendBck[n]);
			}
			break;

		case	COMM_RECV:
// LogMsg(VERB_PARANOID,"[COMM_TESTS] RECV");
			for (int n=0; n<nchunks ;n++) {
				MPI_Recv_init(rGhostFwd[n], sendBytes[n], MPI_BYTE, fwdNeig, 2*fwdNeig+1, MPI_COMM_WORLD, &(rRecvFwd[n]));
				MPI_Recv_init(rGhostBck[n], sendBytes[n], MPI_BYTE, bckNeig, 2*bckNeig,   MPI_COMM_WORLD, &(rRecvBck[n]));
			}
			for (int n=0; n<nchunks ;n++) {
				MPI_Start(&rRecvBck[n]);
				MPI_Start(&rRecvFwd[n]);
			}
			break;

		case	COMM_SDRV:
// LogMsg(VERB_PARANOID,"[COMM_TESTS] SDRV");
			for (int n=0; n<nchunks ;n++) {
				MPI_Send_init(sGhostFwd[n], sendBytes[n], MPI_BYTE, fwdNeig, 2*rank,      MPI_COMM_WORLD, &(rSendFwd[n]));
				MPI_Send_init(sGhostBck[n], sendBytes[n], MPI_BYTE, bckNeig, 2*rank+1,    MPI_COMM_WORLD, &(rSendBck[n]));
				MPI_Recv_init(rGhostFwd[n], sendBytes[n], MPI_BYTE, fwdNeig, 2*fwdNeig+1, MPI_COMM_WORLD, &(rRecvFwd[n]));
				MPI_Recv_init(rGhostBck[n], sendBytes[n], MPI_BYTE, bckNeig, 2*bckNeig,   MPI_COMM_WORLD, &(rRecvBck[n]));
			}
			for (int n=0; n<nchunks ;n++) {
				MPI_Start(&(rRecvBck[n]));
				MPI_Start(&(rRecvFwd[n]));
				MPI_Start(&(rSendFwd[n]));
				MPI_Start(&(rSendBck[n]));
			}
// LogMsg(VERB_PARANOID,"[COMM_TESTS] SDRV Done");LogFlush();
			break;


	case	COMM_WAIT:
// LogMsg(VERB_PARANOID,"[COMM_TESTS] WAIT");
		for (int n=0; n<nchunks ;n++) {
			MPI_Wait(&(rSendFwd[n]), MPI_STATUS_IGNORE);
			MPI_Wait(&(rSendBck[n]), MPI_STATUS_IGNORE);
			MPI_Wait(&(rRecvFwd[n]), MPI_STATUS_IGNORE);
			MPI_Wait(&(rRecvBck[n]), MPI_STATUS_IGNORE);
		}
		for (int n=0; n<nchunks ;n++) {
			MPI_Request_free(&(rSendFwd[n]));
			MPI_Request_free(&(rSendBck[n]));
			MPI_Request_free(&(rRecvFwd[n]));
			MPI_Request_free(&(rRecvBck[n]));
		}
		// LogMsg(VERB_PARANOID,"[COMM_TESTS] FREE");
#ifdef USE_2DCYL
#ifdef USE_GPU
		ghostcylindricalpatch(fIdx);
#endif
#endif
		break;

	}
}

void	Scalar::ghostcylindricalpatch(FieldIndex fIdx)
{
	const size_t ghostsurfBytes = Nxy*fSize; // a line for cyl
	LogMsg(VERB_HIGH,"[sca] patch ghost for loop cylindrical BCs, ghost-line-Bytes %lu GByte %e",ghostsurfBytes,ghostsurfBytes/1.e9);

	void *from, *to;
	if (commRank() == 0){ // only RHO~0 slices have reflected BCs
		if (fIdx == FIELD_M)
		{
			for (int nv =1; nv <= Ng; nv++){
				from = static_cast<void *> (static_cast<char *> (mStart())      + nv * ghostsurfBytes);
				to   = static_cast<void *> (static_cast<char *> (mFrontGhost()) + ghostsurfBytes*(Ng-nv));
				memcpy(to, from, ghostsurfBytes);
			}
		}
		else if (fIdx == FIELD_M2)
		{
			for (int nv =1; nv <= Ng; nv++){
				from = static_cast<void *> (static_cast<char *> (m2Start())      + nv * ghostsurfBytes);
				to   = static_cast<void *> (static_cast<char *> (m2FrontGhost()) + ghostsurfBytes*(Ng-nv));
				memcpy(to, from, ghostsurfBytes);
			}

		}
	} // end RHO=0 BC

	if (commRank() == commSize()-1){ // reflect evenly about outer face rho=Tz-1/2
		if (fIdx == FIELD_M)
		{
			for (int nv =1; nv <= Ng; nv++){
					from = static_cast<void *> (static_cast<char *> (mStart())      + (Nz-nv) * ghostsurfBytes);
				to   = static_cast<void *> (static_cast<char *> (mBackGhost()) + ghostsurfBytes*(nv-1));
				memcpy(to, from, ghostsurfBytes);
			}
		}
		else if (fIdx == FIELD_M2)
		{
			for (int nv =1; nv <= Ng; nv++){
					from = static_cast<void *> (static_cast<char *> (m2Start())      + (Nz-nv) * ghostsurfBytes);
				to   = static_cast<void *> (static_cast<char *> (m2BackGhost()) + ghostsurfBytes*(nv-1));
				memcpy(to, from, ghostsurfBytes);
			}

		}
	} // end RHO=0 BC
}

void	Scalar::exchangeGhosts(FieldIndex fIdx)
{
LogMsg(VERB_PARANOID,"[sca] Exchange Ghosts (fIdx %d)",fIdx);LogFlush();
	recallGhosts(fIdx);
	sendGhosts2(fIdx, COMM_SDRV);
	sendGhosts2(fIdx, COMM_WAIT);
	transferGhosts(fIdx);
LogMsg(VERB_PARANOID,"[sca] Exchange Ghosts Done!");LogFlush();
}

void Scalar::exchangeGhostsM2AsComplex()
{
	const size_t complexSize = 2*fSize;
	const size_t ghostBytes = Ng*Nxy*complexSize;
	char *base = static_cast<char *>(m2Cpu());
	char *physical = base + ghostBytes;
	char *backGhost = physical + Nxyz*complexSize;
	char *lastPhysical = physical + (Nxyz - Ng*Nxy)*complexSize;

	LogMsg(VERB_PARANOID,
	       "[sca] Exchange complex M2 ghosts, ghostBytes %lu", ghostBytes);
	Scalar::sendGeneral(COMM_SDRV, ghostBytes, MPI_BYTE,
	                    physical, backGhost, lastPhysical, base);
	Scalar::sendGeneral(COMM_WAIT, ghostBytes, MPI_BYTE,
	                    physical, backGhost, lastPhysical, base);
}

/* For sending 1st slice from string data backwards */
void	Scalar::sendGhosts3(CommOperation opComm)
{

	/* string data is char = byte*/
	const size_t ghostBytes = Nxy;
	LogMsg(VERB_PARANOID,"[sca] sendGhosts3 ghostBytes %lu GByte %e",ghostBytes,ghostBytes/1.e9);

	void *sB, *rF, *sF, *rB;
	sB = sData();
	rF = static_cast<void *> (static_cast<char *> (sData()) +Nxyz);
	sF = mFrontGhost(); // equal pointers trigger no transfer
	rB = mFrontGhost();
	Scalar::sendGeneral(opComm, ghostBytes, MPI_BYTE, sB, rF, sF, rB);
}



void	Scalar::exchangeStringGhost()
{
LogMsg(VERB_PARANOID,"[sca] Exchange String Ghost ");LogFlush();
	sendGhosts3(COMM_SDRV);
	sendGhosts3(COMM_WAIT);
LogMsg(VERB_PARANOID,"[sca] Exchange String Ghosts Done!");LogFlush();
}











void	Scalar::setField (FieldType newType)
{
	LogMsg(VERB_NORMAL,"\n",newType);
	LogMsg(VERB_NORMAL,"[sca] Called setField to %d !",newType);

	if (fieldType == FIELD_WKB) {
		LogError("Warning: conversion from WKB field not supported");
		return;
	}

	switch (newType)
	{
		case FIELD_AXION_MOD:
		case FIELD_AXION:
		if (fieldType & FIELD_AXION){
			LogError ("Error: transformation from axion to axion irrelevant");
			break;
		}
			fSize /= 2;
			shift *= 2;
			fieldType = newType;

			LogMsg(VERB_NORMAL,"[sca] fSize set to %d, shift set to %d ", fSize, shift);
			LogMsg(VERB_NORMAL,"[sca] Field set to AXION (%d)!",fieldType);
#ifdef  USE_GPU
			if (device == DEV_GPU && lowmemgpu)
			{
				m2_d = static_cast<void *>(static_cast<char *>(m_d)+fSize*Nxyz_g);
				LogMsg(VERB_NORMAL,"[sca] lowmemgpu uses the second half of m as m2 (potential risks! change it soon)",fieldType);
			}
#endif
		break;

		case	FIELD_SAXION:
			if (fieldType & FIELD_AXION) {
				LogMsg (VERB_NORMAL, "[sca] WARNING: Transformation from axion to saxion assumes the field was created as saxion. Otherwise errors will ensue.");
				fSize *= 2;
				shift /= 2;
				fieldType = newType;
				LogMsg(VERB_NORMAL,"[sca] fSize set to %d, shift set to %d ", fSize, shift);
				LogMsg(VERB_NORMAL,"[sca] Field set to AXION (%d)!",fieldType);
			}
			break;

		case	FIELD_NAXION:
			if ( !(fieldType & FIELD_AXION) )
				LogError ("Error: transformation to naxion only available from axion mode");
			else
				fSize *= 2;

				if (device != DEV_GPU)
					shift /= 2;

				fieldType = FIELD_NAXION;
				LogMsg(VERB_NORMAL,"[sca] Field set to NAXION !");
			break;

		case	FIELD_PAXION:
			if ( !(fieldType & FIELD_AXION) )
				LogError ("Error: transformation to paxion only available from axion mode");
			else
				fieldType = FIELD_PAXION;
				LogMsg(VERB_NORMAL,"[sca] Field set to PAXION (nothing was done at the Scalar class-level)!");
			break;


		default:
			LogError ("Error: transformation not supported");
			break;

	}
}


void	Scalar::setMMomSpace (bool foli)
{
	mmomspace = foli;
}
void	Scalar::setVMomSpace (bool foli)
{
	vmomspace = foli;
}

void	Scalar::setReduced (bool eRed, size_t nLx, size_t nLy, size_t nLz)
{
	eReduced = eRed;

	if (eRed == true) {
		rNx = nLx;
		rNy = nLy;
		rNz = nLz;
	} else {
		rNx = Nx;
		rNy = Nx;
		rNz = Nz;
	}
}
void	Scalar::setReduced (bool eRed, size_t nLx, size_t nLz)
{
	setReduced (eRed,  nLx, nLx, nLz);
}

void	Scalar::setDims	(size_t newnLx, size_t newnLy, size_t newnLz)
{
	LogMsg (VERB_NORMAL, "[sf] Call reset of axion dimensions from (%d,%d,%d) to (%d,%d,%d)!",Nx,Ny,Nz,newnLx,newnLy,newnLz);
	if (newnLx < Nx && newnLz < Nz){
		Nx     = newnLx;
		Ny     = newnLy;
		Nxy    = newnLx*newnLy;
		Nxyz   = newnLx*newnLy*newnLz;
		Nz     = newnLz;
		Tz     = Nz*nSplit;
		Nz_g   = newnLz + 2*Ng;
		Nxyz_g = newnLx*newnLy*(newnLz + 2*Ng);
		LogMsg (VERB_NORMAL, "[sf] Dimensions reset - but FFTs not changed, RENEW THE PLANS MANUALLY!");
	} else
	LogMsg (VERB_NORMAL, "[sf] Cannot increase data size. dismissed!");
}

void	Scalar::setDims	(size_t newnLx, size_t newnLz)
{
	LogMsg (VERB_NORMAL, "[sf] Call reset of axion dimensions from (%d,%d,%d) to (%d,%d,%d)!",Nx,Ny,Nz,newnLx,newnLx,newnLz);
	if (newnLx < Nx && newnLz < Nz){
		Nx     = newnLx;
		Ny     = newnLx;
		Nxy    = newnLx*newnLx;
		Nxyz   = newnLx*newnLx*newnLz;
		Nz     = newnLz;
		Tz     = Nz*nSplit;
		Nz_g   = newnLz + 2*Ng;
		Nxyz_g = newnLx*newnLx*(newnLz + 2*Ng);
		LogMsg (VERB_NORMAL, "[sf] Dimensions reset - but FFTs not changed, RENEW THE PLANS MANUALLY!");
	} else
	LogMsg (VERB_NORMAL, "[sf] Cannot increase data size. dismissed!");
}

// we reserve space and point pointers
void	Scalar::setModes ()
{
	// nmodes must be a multiple of mAlign
	LogMsg(VERB_NORMAL,"[Setting Modes for linear evolution]");
	LogMsg(VERB_NORMAL,"[SML] modes requested %zu, alignment %zu", nmodes, mAlign);
	if ( (nmodes*sizeof(double))%mAlign > 0 ){
			LogMsg(VERB_NORMAL,"[SML] local mode count %zu is not aligned to %zu bytes; rounding up",nmodes,mAlign);
			nmodes = (((nmodes*sizeof(double))/mAlign)+1)*mAlign/sizeof(double);
			LogMsg(VERB_NORMAL,"[SML] local modes %zu",nmodes);
	}
	LogMsg(VERB_NORMAL, "[SML] allocating Mode data");
	alignAlloc ((void**) &m_a,   mAlign, nmodes*sizeof(double));
	alignAlloc ((void**) &v_a,   mAlign, nmodes*sizeof(double));
	alignAlloc ((void**) &m2_a,  mAlign, nmodes*sizeof(double));
	alignAlloc ((void**) &g_a,   mAlign, nmodes*sizeof(double));
	alignAlloc ((void**) &k_a,   mAlign, nmodes*sizeof(double));
	alignAlloc ((void**) &k2_a,  mAlign, nmodes*sizeof(double));
#ifdef USE_GPU
	if (device == DEV_GPU)
	{
		checkCudaErrors(cudaMalloc(&m_a_d,  nmodes*sizeof(double)));
		checkCudaErrors(cudaMalloc(&v_a_d,  nmodes*sizeof(double)));
		checkCudaErrors(cudaMalloc(&m2_a_d, nmodes*sizeof(double)));
		checkCudaErrors(cudaMalloc(&k_a_d,  nmodes*sizeof(double)));
		checkCudaErrors(cudaMalloc(&k2_a_d, nmodes*sizeof(double)));
		checkCudaErrors(cudaMalloc(&g_a_d,  nmodes*sizeof(double)));
	}
#endif
	LogMsg(VERB_NORMAL,"[SML Modes for linear evolution] good!");
}

void Scalar::transferModesDev()
{
#ifndef USE_GPU
	if (device == DEV_GPU) LogError("Mode GPU transfer requested without GPU support");
#else
	if (device != DEV_GPU || nmodes == 0) return;
	const size_t bytes = nmodes*sizeof(double);

	/* Linear modes are normally prepared before the Scalar is moved to the
	 * requested device.  Allocate their device mirrors lazily in that case. */
	if (m_a_d  == nullptr) checkCudaErrors(cudaMalloc(&m_a_d,  bytes));
	if (v_a_d  == nullptr) checkCudaErrors(cudaMalloc(&v_a_d,  bytes));
	if (m2_a_d == nullptr) checkCudaErrors(cudaMalloc(&m2_a_d, bytes));
	if (k_a_d  == nullptr) checkCudaErrors(cudaMalloc(&k_a_d,  bytes));
	if (k2_a_d == nullptr) checkCudaErrors(cudaMalloc(&k2_a_d, bytes));
	if (g_a_d  == nullptr) checkCudaErrors(cudaMalloc(&g_a_d,  bytes));

	checkCudaErrors(cudaMemcpy(m_a_d,  m_a,  bytes, cudaMemcpyHostToDevice));
	checkCudaErrors(cudaMemcpy(v_a_d,  v_a,  bytes, cudaMemcpyHostToDevice));
	checkCudaErrors(cudaMemcpy(m2_a_d, m2_a, bytes, cudaMemcpyHostToDevice));
	checkCudaErrors(cudaMemcpy(k_a_d,  k_a,  bytes, cudaMemcpyHostToDevice));
	checkCudaErrors(cudaMemcpy(k2_a_d, k2_a, bytes, cudaMemcpyHostToDevice));
	checkCudaErrors(cudaMemcpy(g_a_d,  g_a,  bytes, cudaMemcpyHostToDevice));
#endif
}

void Scalar::transferModesCpu()
{
#ifndef USE_GPU
	if (device == DEV_GPU) LogError("Mode GPU transfer requested without GPU support");
#else
	if (device != DEV_GPU || nmodes == 0) return;
	const size_t bytes = nmodes*sizeof(double);
	if (m_a_d == nullptr || v_a_d == nullptr || m2_a_d == nullptr) {
		LogError("Mode GPU download requested before allocating mode storage");
		exit(1);
	}
	checkCudaErrors(cudaMemcpy(m_a, m_a_d, bytes, cudaMemcpyDeviceToHost));
	checkCudaErrors(cudaMemcpy(v_a, v_a_d, bytes, cudaMemcpyDeviceToHost));
	checkCudaErrors(cudaMemcpy(m2_a, m2_a_d, bytes, cudaMemcpyDeviceToHost));
#endif
}


// GENERAL BACKGROUND UPDATE REQUIRED!
double	Scalar::Rfromct (const double ct)
{
	// Returns scale factor R = R(ct) conformal time ct
	return bckgnd->R(ct);
}

void	Scalar::updateR ()
{
	// updates scale factor R = z^frw
	*R = Rfromct(*z);
}

double	Scalar::LambdaP ()
{
	// Returns The value of Lambda with PRS trick IF needed
	return bckgnd->LambdaP(*z);
}

double	Scalar::Msa ()
{
	// Returns The value of Msa with PRS trick, or Physical strings
LogMsg(VERB_PARANOID,"[sca:msa] LambdaPhysical %.2f msa %.2f",LambdaP(),sqrt(2.0*LambdaP()) * (*R) * bckgnd->PhysSize()/Length() );
		return  sqrt(2.0*LambdaP()) * (*R) * bckgnd->PhysSize()/Length() ;
}

double  Scalar::HubbleMassSq  ()
{
	return bckgnd->Rpp(*z);
}

double  Scalar::Rpp  ()
{
	// R''/R
	return bckgnd->Rpp(*z);
}

double  Scalar::HubbleConformal  ()
{
	// R'/R = frw/z
	// since we have R=z^frw
	//except in the case where frw = 0,1
	int fr = (int) bckgnd->Frw();
	double Rp = (fr == 0 || fr == 1) ? 0.0 : (bckgnd->Frw())/(*zV());
	LogMsg(VERB_PARANOID,"[sca:HC] %.2e (legacy!)",Rp);
	return Rp ;
}

double	Scalar::AxionMass  () {
	return std::sqrt(bckgnd->AxionMass2(*z));
}

double	Scalar::AxionMassSq() {
	return bckgnd->AxionMass2(*z);
}

// time integral of the axion mass^2 R^n assuming it is a truncated power law
// and R = z^frw
double	Scalar::IAxionMassSqn(double z0, double z, int nn) {

	double aMass;
	double RNow      = *RV();
	double &zThRes   = bckgnd->ZThRes();
	double &zRestore = bckgnd->ZRestore();
	double &indi3    = bckgnd->Indi3();
	double &nQcd     = bckgnd->QcdExp();

	// assume zrestore is infty
	// exponent of the time integral
	if (z > z0){
		if (z <= zThRes){
			double exponent = (bckgnd->Frw())*(nQcd+nn) +1;
			double inte = (pow(z, exponent)-pow(z0, exponent))*indi3*indi3/(exponent);
			return inte;
		}
		if ( (z > zThRes) && (z0 < zThRes)){
			double exponent = (bckgnd->Frw())*(nQcd+nn) +1;
			double inte = (pow(zThRes, exponent)-pow(z0, exponent))*indi3*indi3/(exponent);
			exponent = (bckgnd->Frw())*(nn) +1;
			inte += (pow(z, exponent)-pow(zThRes, exponent))*indi3*indi3/(exponent);
			return inte;
		}
		if ( z > zThRes && (z0 >= zThRes)){
			double exponent = (bckgnd->Frw())*(nn) +1;
			double inte = (pow(z, exponent)-pow(z0, exponent))*indi3*indi3/(exponent);
			return inte;
		}
	} else {
		if (z0 <= zThRes){
			double exponent = (bckgnd->Frw())*(nQcd+nn) +1;
			double inte = (pow(z, exponent)-pow(z0, exponent))*indi3*indi3/(exponent);
			return inte;
		}
		if ( (z0 > zThRes) && (z < zThRes)){
			double exponent = (bckgnd->Frw())*(nn) +1;
			double inte = (pow(zThRes, exponent)-pow(z0, exponent))*indi3*indi3/(exponent);
			exponent = (bckgnd->Frw())*(nQcd+nn) +1;
			inte += (pow(z, exponent)-pow(zThRes, exponent))*indi3*indi3/(exponent);
			return inte;
		}
		if ( z0 > zThRes && (z >= zThRes)){
			double exponent = (bckgnd->Frw())*(nn) +1;
			double inte = (pow(z, exponent)-pow(z0, exponent))*indi3*indi3/(exponent);
			return inte;
		}
	}
}

// 2nd time integral of the axion mass^2 R^n assuming it is a truncated power law
// and R = z^frw
double	Scalar::IIAxionMassSqn(double z0, double z, int nn) {

	double aMass;
	double RNow      = *RV();
	double &zThRes   = bckgnd->ZThRes();
	double &zRestore = bckgnd->ZRestore();
	double &indi3    = bckgnd->Indi3();
	double &nQcd     = bckgnd->QcdExp();

	// assume zrestore is infty
	// exponent of the time integral
	if (z>z0){
		if (z <= zThRes){
			double exponent = (bckgnd->Frw())*(nQcd+nn) +1;
			double inte = (pow(z, exponent+1)-pow(z0, exponent+1))*indi3*indi3/(exponent*(exponent+1))
										- pow(z0, exponent)*(z-z0)*indi3*indi3/(exponent);
			return inte;
		}
		if ( (z > zThRes) && (z0 < zThRes)){
			double exponent = (bckgnd->Frw())*(nQcd+nn) +1;
			double inte = (pow(zThRes, exponent+1)-pow(z0, exponent+1))*indi3*indi3/(exponent*(exponent+1))
										- pow(z0, exponent)*(zThRes-z0)*indi3*indi3/(exponent);
			exponent = (bckgnd->Frw())*(nn) +1;
			inte += (pow(z, exponent+1)-pow(zThRes, exponent+1))*indi3*indi3/(exponent*(exponent+1))
										- pow(zThRes, exponent)*(z-zThRes)*indi3*indi3/(exponent);
			return inte;
		}
		if ( z > zThRes && (z0 >= zThRes)){
			double exponent = (bckgnd->Frw())*(nn) +1;
			double inte = (pow(z, exponent+1)-pow(z0, exponent+1))*indi3*indi3/(exponent*(exponent+1))
										- pow(z0, exponent)*(z-z0)*indi3*indi3/(exponent);
			return inte;
		}
	} else {
		if (z0 <= zThRes){
			double exponent = (bckgnd->Frw())*(nQcd+nn) +1;
			double inte = (pow(z, exponent+1)-pow(z0, exponent+1))*indi3*indi3/(exponent*(exponent+1))
										- pow(z0, exponent)*(z-z0)*indi3*indi3/(exponent);
			return inte;
		}
		if ( (z0 > zThRes) && (z < zThRes)){
			double exponent = (bckgnd->Frw())*(nn) +1;
			double inte = (pow(zThRes, exponent+1)-pow(z0, exponent+1))*indi3*indi3/(exponent*(exponent+1))
										- pow(z0, exponent)*(zThRes-z0)*indi3*indi3/(exponent);
			exponent = (bckgnd->Frw())*(nQcd+nn) +1;
			inte += (pow(z, exponent+1)-pow(zThRes, exponent+1))*indi3*indi3/(exponent*(exponent+1))
										- pow(zThRes, exponent)*(z-zThRes)*indi3*indi3/(exponent);
			return inte;
		}
		if ( z > zThRes && (z0 >= zThRes)){
			double exponent = (bckgnd->Frw())*(nn) +1;
			double inte = (pow(z, exponent+1)-pow(z0, exponent+1))*indi3*indi3/(exponent*(exponent+1))
										- pow(z0, exponent)*(z-z0)*indi3*indi3/(exponent);
			return inte;
		}
	}

}
// Saxion mass squared, perhaps the following functions could be rewriten to use this one
double  Scalar::SaxionMassSq  ()
{
	return bckgnd->SaxionMass2(*z);
}

double	Scalar::dzSize	   () {
	return dzSize	(*zV());
}

/* TODO Need to update everything to zNow */
double	Scalar::dzSize	   (double zNow) {
	double RNow = Rfromct(zNow);
	double oodl = ((double) Nx)/bckgnd->PhysSize();
	double mAx2 = AxionMassSq(zNow);
	double lamP = bckgnd->LambdaP(zNow);
	double mAfq = 0.;
	auto   &pot = bckgnd->QcdPot();

	double dct   = 0.0;
	double RNext = RNow;

	switch (fieldType) {
		case FIELD_SAXION:
		{
			double mSfq = 0.;
			mAfq = sqrt(mAx2*(RNow*RNow) + 12.*oodl*oodl);
			mAfq = std::max(mAfq,HubbleMassSq());
			double facto = 1.;
			if ((pot & V_PQ) == V_PQ2)
							facto = 2. ;
			mSfq = std::sqrt(2.*lamP*RNow*RNow*facto*facto + 12.*oodl*oodl);
			dct = wDz/std::max(mSfq,mAfq) ;
		}
		break;

		case FIELD_AXION:
		case FIELD_AXION_MOD:
		case FIELD_WKB:
			if (k_a == nullptr)
				dct = wDz/std::sqrt(mAx2*(RNow*RNow) + 12.*(oodl*oodl));
			else
				{
				dct = wDz/std::sqrt(mAx2*(RNow*RNow) + 12.*(oodl*oodl));
				const double maximumK = nmodes == 0
				                      ? 0.0 : static_cast<double*>(k_a)[nmodes-1];
				if (maximumK > 0.0)
					dct = min(dct,wDz/maximumK);
				}
		break;

		case FIELD_NAXION:
		case FIELD_PAXION:
			{
				/* w = k^2//(\sqrt(m2+k2)+m2) is the safe formula */
				double w =(12.*oodl*oodl)/(std::sqrt(12*oodl*oodl + mAx2*RNow*RNow) + std::sqrt(mAx2)*RNow) ;
				dct = wDz/w ;
				LogMsg(VERB_PARANOID,"[sca:ct] PNaxion w %e wDz %e mAx2 %e R %e",w,wDz,std::sqrt(mAx2),RNow);
			}
		break;
		default:
			dct = 0.0;
			LogError(" dz set to 0 because FIELD is undefined!");
		break;
	}

	/* Do not allow to jump over z/10 or Rc */
	// if (fieldType != FIELD_PAXION){
	// 	LogMsg(VERB_PARANOID,"[sca:ct] >> ct forced to ct/10 ",dct,zNow);
	// 	dct = std::min(dct,zNow/10.);
	// 	}

	RNext = Rfromct(zNow + dct);
	if ( (RNow < bckgnd->ZThRes()) && (RNext > bckgnd->ZThRes()) && (bckgnd->Frw() != 0.0))
		{
			/*This would set the next point to Rc but it can be stuck*/
			// dct = pow(bckgnd->ZThRes(),1.0/bckgnd->Frw()) - zNow;
			/* Rather, go a ministep ahead */
			double zNext = zNow + dct;
			dct = pow(bckgnd->ZThRes()+ 0.001*(RNext-bckgnd->ZThRes()),1.0/bckgnd->Frw()) - zNow;
			LogMsg(VERB_PARANOID,"[sca:ct] >> dct decreased to %e just jump over Rc [ct,ct_Next,ct+sct]",dct, zNow, zNext,zNow+dct);
		}
	LogMsg(VERB_HIGH,"[sca:ct] dct = %e ct = %e",dct,zNow);
	return dct;
}

/* Calculates a suggested time-stepping 
based on non-linear and linear parts of potential
It is potential-based, so each propagator and 
potential get a different treatment 

It should suggest the frequency needed 

_adaptive_time_freq
_adaptive_time_next_eval
_adaptive_time_dt

*/

double	Scalar::dct_Adaptive	   () {

	bool nonlinear = false;

	if (_adaptive_time_next_eval > 0){
		LogMsg(VERB_HIGH,"[sca] dt eval linear, %d to go non-linear",
			_adaptive_time_next_eval);
	}
	else {
		nonlinear = true;
		LogMsg(VERB_HIGH,"[sca] dt re-evaluation (%d)",_adaptive_time_next_eval);
	}

#ifdef USE_2DCYL
	/* The cylindrical collapse is localized on the physical z=0 line and can
	 * change faster than the generic cached nonlinear estimate. */
	nonlinear = true;
#endif

	// generic things we might need
	double ct   = *zV();
	double R    = Rfromct(ct);
	double wDz_ = wDz; // now a global parm, merge into icdata!
	auto   &pot = bckgnd->QcdPot();

	double dct_l  = 0.0;
	double dct_nl = -1.0;

	// recalculate, just in case
	kmax = 3.1416*1.41*Nx/bckgnd->PhysSize();
	switch(fieldType){
		case FIELD_SAXION:
		{
			//              V = lambda * (phi^2-R^2)^2/4
			// EOM          phi''-Lap phi + lambda phi (phi^2-R^2) + ... 
			// ACC   		Lap phi + lambda [ (3phi^2-R2)] dphi
			// ACC_LIN		w2 = k2 + 2lambda R^2    (phi=R)
			// dz suggested is always wdz_paramter/sqrt( dACC/dphi )
			// w2_NL        k^2 + lambda [ (3phi^2-R2)]
			// missing PQ2
			double lamP = bckgnd->LambdaP(ct);
			double MADX = kmax*kmax + lamP*(2*R*R);
			dct_l  = wDz/std::sqrt(MADX);

			if (nonlinear){
#ifdef USE_GPU
			#ifdef USE_2DCYL
			/* z=0 belongs to rank zero; reduce its maxima on the device. */
			#else
			this->transferCpu(FIELD_MV);
			#endif
#endif
			const size_t adaptive_points =
#ifdef USE_2DCYL
				(commRank() == 0 ? Nx : 0);
#else
				Nxyz;
#endif
			double gpu_phi2_max = 0.0, gpu_velocity_max = 0.0;
			bool gpu_line_max = false;
#if defined(USE_GPU) && defined(USE_2DCYL)
			if (device == DEV_GPU && commRank() == 0) {
				const void *velocity_start = static_cast<const char *>(vGpu()) + Ng_v*Nxy*fSize;
				adaptiveLineMaxGpu(mGpuStart(), velocity_start, Nx,
				                    precision == FIELD_SINGLE,
				                    static_cast<void *>(((cudaStream_t *)sStreams)[0]),
				                    gpu_phi2_max, gpu_velocity_max);
				gpu_line_max = true;
			}
#endif
			if (precision == FIELD_SINGLE)
			{
				float *fieldc = static_cast<float*>(mStart());
				float *fieldv = static_cast<float*>(vStart());
				float max = 0.f, v_max = 0.f;
				if (gpu_line_max) {
					max = static_cast<float>(gpu_phi2_max);
					v_max = static_cast<float>(gpu_velocity_max);
				} else {
				#pragma omp parallel for schedule(static) reduction(max:max, v_max) 
				for (size_t i = 0 ; i < adaptive_points; i++){
					float candidate = fieldc[2*i]*fieldc[2*i]+fieldc[2*i+1]*fieldc[2*i+1];
					float vandidate = std::max(std::abs(fieldv[2*i]),std::abs(fieldv[2*i+1]));
					max = std::max(max, candidate);
					v_max = std::max(v_max, vandidate);
				}
				}
				double phi2_veq = R*R + std::sqrt(2/lamP)*((double) v_max);
				if (phi2_veq>9.0 || max > 9.0)
					LogMsg(VERB_HIGH,"[sca:dt] Warning, large potential! phi^2_MAX = %e phi^2_veq = %e",max,phi2_veq);
				phi2_veq = std::max((double) max,phi2_veq);
				double globi = phi2_veq;
				MPI_Allreduce(&phi2_veq, &globi, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
				MADX    = kmax*kmax + lamP*(3*globi-R*R);
				
				dct_nl  = wDz/std::sqrt(MADX);				
			} 
			else if (precision == FIELD_DOUBLE){
				double *fieldc = static_cast<double*>(mStart());
				double *fieldv = static_cast<double*>(vStart());
				double max = 0.0, v_max = 0.0;
				if (gpu_line_max) {
					max = gpu_phi2_max;
					v_max = gpu_velocity_max;
				} else {
				#pragma omp parallel for schedule(static) reduction(max:max,v_max)
				for (size_t i = 0 ; i < adaptive_points; i++){
					double candidate = fieldc[2*i]*fieldc[2*i]+fieldc[2*i+1]*fieldc[2*i+1];
					double vandidate = std::max(std::abs(fieldv[2*i]),std::abs(fieldv[2*i+1]));
					max = std::max(max, candidate);
					v_max = std::max(v_max, vandidate);
				}
				}
				double phi2_veq = R*R + std::sqrt(2/lamP)*(v_max);
				if (phi2_veq>9.0 || max > 9.0)
					LogMsg(VERB_HIGH,"[sca:dt] Warning, large potential! phi^2_MAX = %e phi^2_veq = %e",max,phi2_veq);
				phi2_veq = std::max(max,phi2_veq);
				double globi = phi2_veq;
				MPI_Allreduce(&phi2_veq, &globi, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
				MADX    = kmax*kmax + lamP*(3*globi-R*R);
				
				dct_nl  = wDz/std::sqrt(MADX);				
			} else {LogError("Wrong precision!");}
			} // end if nonlinear
		}
		break;
		case FIELD_AXION:
		case FIELD_AXION_MOD:
		case FIELD_WKB:

		{	
			if (PaxionMode())
			{
				/* Linear paxion modes retain the acoustic metric source.  Resolve
				 * both the full Bogoliubov operator and k/sqrt(3) forcing frequency.
				 * Use the stored radial grid: its last mode can lie above the generic
				 * lattice estimate used by the 3-D propagators. */
				const double modeKmax = NModes() > 0
				    ? std::abs(static_cast<const double *>(k_Cpu())[NModes()-1])
				    : kmax;
				const double mass = AxionMass();
				const double omega = mass*R;
				const double kinetic = omega > 0.0
				    ? modeKmax*modeKmax/(2.0*omega) : modeKmax;
					/* The k/sqrt(3) clock belongs to the analytical radiation-era
					 * metric source.  Without that RHS, only the paxion operator
					 * constrains the step. */
					const double acoustic = (bckgnd->ICData().lme_no_rhs
					                      || bckgnd->ICData().paxion_no_rhs)
					    ? 0.0 : modeKmax/std::sqrt(3.0);

				/* Match selfCoefficients() in propPaxionMode.cpp.  The old beta/R^2
				 * estimate is a source coefficient, not the homogeneous-mode
				 * self-interaction frequency, and allowed explicit RK4 to become
				 * unstable shortly after the WKB handoff. */
				const double u0re = static_cast<const double *>(m_aCpu())[0];
				const double u0im = static_cast<const double *>(v_aCpu())[0];
				const double number = u0re*u0re + u0im*u0im;
				double A = 0.0;
				double bMagnitude = 0.0;
				if (omega > 0.0 && number > 0.0)
				{
					const double x2 = number/(2.0*mass*R*R*R);
					const double x = std::sqrt(x2);
					double h, xhp;
					if (x < 1.e-4)
					{
						const double x4 = x2*x2;
						h = -0.5*x2 + x4/12.0;
						xhp = -x2 + x4/3.0;
					}
					else
					{
						const double j1v = ::j1(2.0*x);
						h = j1v/x - 1.0;
						xhp = 2.0*(x*::j0(2.0*x) - j1v)/x;
					}
					const double g = 0.5*omega*h;
					A = g + 0.25*omega*xhp;
					bMagnitude = 0.25*omega*xhp;
				}
				const double modeFrequency = kinetic + std::abs(A)
				                           + std::abs(bMagnitude);
				dct_l = wDz/std::max({modeFrequency, acoustic, 1.e-30});
				if (nonlinear)
					nonlinear = false;
				break;
			}
			/* For the conformal field Psi=R*theta, the potential force is
			 * -m_a^2 R^3 sin(Psi/R).  Its largest linear curvature is
			 * therefore m_a^2 R^2, not m_a^2.  Keep this consistent with
			 * dzSize(), which uses the same physical frequency bound. */
			double MADX = kmax*kmax + AxionMassSq()*R*R;
			dct_l  = wDz/std::sqrt(MADX);
			if (nonlinear)
				nonlinear = false;
		}
		break;
		case FIELD_PAXION:
		{
			// EOM          UPS' = Lap UPS/2mc - beta/8R^2|UPS|^2 UPS
			// freq         w = k^2/2mc - beta|UPS|^2/8R^2
			// dt           wDz/freq
			double g    = std::abs(bckgnd->ICData().beta)/(8.0*R*R);
			double mc2  = AxionMassSq(*zV())*R*R;
			// this definition avoids problems when mass is too small
			double m    = std::sqrt(kmax*kmax + mc2) + std::sqrt(mc2);
			double MADX = kmax*kmax/m;
			dct_l       = wDz/MADX;
#ifdef USE_GRAV
			/* Phi obeys Phi''+4 H Phi'-(1/3) lap Phi=0.  Its UV frequency
			 * remains k/sqrt(3), even when the Schrödinger kinetic frequency
			 * k^2/(2 m_a R) has become very small. */
			if (GravityEnabled())
				dct_l = std::min(dct_l, wDz*std::sqrt(3.0)/kmax);
#endif

			if (nonlinear)
			{
#ifdef USE_GPU
			this->transferCpu(FIELD_MV);
#endif
			if (precision == FIELD_SINGLE)
			{
				float *fieldr = static_cast<float*>(mStart());
				float *fieldi = static_cast<float*>(vStart());
				float max = 0;
				#pragma omp parallel for schedule(static) reduction(max:max)
				for (int i = 0 ; i < Nxyz; i++){
					float candidate = fieldr[i]*fieldr[i]+fieldi[i]*fieldi[i];
					max = std::max(max, candidate);
				}
				float globi = max;
				MPI_Allreduce(&max, &globi, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
				if (g*globi>kmax*kmax/m)
					LogMsg(VERB_HIGH,"[sca:dt] Warning, large potential! kmax*kmax/m = %e g|UPS|^2 = %e (g= %e)",kmax*kmax/m,g*globi,g);

				MADX    = kmax*kmax/m + g*globi;
				dct_nl  = wDz/MADX;
			} 
			else if (precision == FIELD_DOUBLE){
				double *fieldr = static_cast<double*>(mStart());
				double *fieldi = static_cast<double*>(vStart());
				double max = 0;
				#pragma omp parallel for schedule(static) reduction(max:max)
				for (int i = 0 ; i < Nxyz; i++){
					double candidate = fieldr[i]*fieldr[i]+fieldi[i]*fieldi[i];
					max = std::max(max, candidate);
				}
				double globi = max;
				MPI_Allreduce(&max, &globi, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
				if (g*globi>kmax*kmax/m)
					LogMsg(VERB_HIGH,"[sca:dt] Warning, large potential! kmax*kmax/m = %e g|UPS|^2 = %e (g= %e)",kmax*kmax/m,g*globi,g);				
				MADX    = kmax*kmax/m + g*globi;
				dct_nl  = wDz/MADX;
			} else {LogError("Wrong precision!");}
			} //end nonlinear
		}
		break;
		default:
			LogError(" dz set to 0 because FIELD is undefined!");
		break;
	}

	_adaptive_time_next_eval--;

	/* now estimate when to estimate again based on dct_l-dct_nl
	BASICS: 
	- recalculate NL at least once every ~20 time-steps
	- if NL dominates: 
		- if stable ... extrapolate and recalculate less time-steps
		- if unstable ... more
	- if NL < 5% recalculate every ~20 time-steps
	*/
	if (nonlinear){
		// hist.push(t, dt_l, dt_nl);

		if (dct_nl > dct_l*(1.0-0.1))
			_adaptive_time_next_eval = 100;
		else 
			_adaptive_time_next_eval = 10;
	
		LogMsg(VERB_HIGH,"[sca:dt] dct_NL = %e (dct_L = %e ) (wDz_eff %e) ct = %e",dct_nl, dct_l,wDz*dct_nl/dct_l,ct);
		_adaptive_time_dct = dct_nl;
		return dct_nl;
	} else {
		dct_nl = std::min(dct_l,_adaptive_time_dct); 
		if (_adaptive_time_dct<dct_l)
			LogMsg(VERB_HIGH,"[sca:dt] dct_NL (adopted) = %e (dct_L = %e ) (wDz_eff %e) ct = %e",_adaptive_time_dct,dct_l, wDz*dct_nl/dct_l, ct);
		else 
			LogMsg(VERB_HIGH,"[sca:dt] dct_L = %e ct = %e",dct_l, ct);
		return dct_nl;
	}
	LogFlush();
	
}


double Scalar::SaxionShift()
{
	double alpha = AxionMassSq()/bckgnd->LambdaP (*z);
	double discr = 4./3.-9.*alpha*alpha;
	return	((discr > 0.) ? ((2./sqrt(3.))*cos(atan2(sqrt(discr),3.0*alpha)/3.0)-1.) : ((2./sqrt(3.))*cosh(atanh(sqrt(-discr)/(3.0*alpha))/3.0)-1.));
}

double  Scalar::Saskia  ()
{
	auto   &pot = bckgnd->QcdPot();

	switch  (pot & V_QCD) {
		case    V_QCD0:
		case    V_QCDV:
			return 0.0;
		break;

		case    V_QCD1:
			if 			((pot & V_PQ) & (V_PQ1 | V_PQ3)){
				double sh = SaxionShift();
				LogMsg(VERB_PARANOID,"[sca:Saskia] Shift PQ1(3) %e",sh);
				return sh;
			}
			else if ((pot & V_PQ) == V_PQ2)
			{
				double sh = rsvPQ2(AxionMassSq()/bckgnd->LambdaP (*z));
				LogMsg(VERB_PARANOID,"[sca:Saskia] Shift PQ2 %e",sh);
				return sh ;
			}

		break;

		// This is yet to be computed
		case    V_QCD2:
			return  0.;
		break;

		default :
			return  0;
			break;
	}

	return  0.;
}

double	Scalar::AxionMass  (const double RNow) {

	return std::sqrt(bckgnd->AxionMass2(RNow));
}

double	Scalar::AxionMassSq(const double ct) {
	return bckgnd->AxionMass2(ct);
}

double  Scalar::SaxionMassSq  (const double RNow)
{
	return bckgnd->SaxionMass2(RNow);
}

double Scalar::SaxionShift(const double ct)
{
	double alpha = AxionMassSq(ct)/bckgnd->LambdaP(ct);
	double discr = 4./3.-9.*alpha*alpha;

	return	((discr > 0.) ? ((2./sqrt(3.))*cos(atan2(sqrt(discr),3.0*alpha)/3.0)-1.) : ((2./sqrt(3.))*cosh(atanh(sqrt(-discr)/(3.0*alpha))/3.0)-1.));
}

double  Scalar::Saskia  (const double ct)
{
	auto   &pot = bckgnd->QcdPot();

	switch  (pot & V_QCD) {
		case    V_QCD0:
		case    V_QCDV:
			return 0.0;
		break;

		case    V_QCD1:
			if 			((pot & V_PQ) & (V_PQ1 | V_PQ3)){
				double sh = SaxionShift();
				LogMsg(VERB_PARANOID,"[sca:Saskia] Shift PQ1 %e",sh);
				return sh;
			}
			else if ((pot & V_PQ) == V_PQ2)
			{
				double sh = rsvPQ2(AxionMassSq()/bckgnd->LambdaP (*z));
				LogMsg(VERB_PARANOID,"[sca:Saskia] Shift PQ2 %e",sh);
				return sh ;
			}

		break;

		// This is yet to be computed
		case    V_QCD2:
			return  0.;
		break;

		default :
			return  0;
			break;
	}

	return  0.;
}

void Scalar::setCO(size_t N)
{
    co.assign(N, 0.0);
    cop.assign(N, 0.0);

    if (N == 0) return;

    long double factN = 1.0L;
    for (size_t i = 2; i <= N; ++i)
        factN *= (long double)i;

    const long double num = factN * factN;

    long double factNmK = factN;   // will update from (N-1)! downward
    long double factNpK = factN;   // will update from (N+1)! upward

    // Start with k=1:
    factNmK /= (long double)N;     // (N-1)!
    factNpK *= (long double)(N+1); // (N+1)!

    for (size_t k = 1; k <= N; ++k)
    {
        long double sgn = (k % 2) ? 1.0L : -1.0L;
        long double denom = factNmK * factNpK;
        long double kk = (long double)k;

        co[k-1]  = (double)(2.0L * sgn * num / (kk * kk * denom));
        cop[k-1] = (double)(sgn * num / (kk * denom));

        if (k < N) {
            factNmK /= (long double)(N - k);
            factNpK *= (long double)(N + k + 1);
        }
    }
}


// void	Scalar::setCO(size_t newN)
// {
// 	co.resize(newN); co.assign(newN, 0.);
// 	cop.resize(newN); cop.assign(newN, 0.);
//
// 	switch(newN)
// 	{
// 		case 0:
// 		break;
//
// 		case 1:
// 		default:
// 			co = {1.}  ;
// 			cop = {1./2.} ;
// 			break;
// 		case 2:
// 			co = {4./3., -1./12.};
// 			cop = {2./3., -1./12.};
// 			break;
// 		case 3:
// 			co = {1.5, -3./20.0,1./90.};
// 			cop = {3./4., -3./20.0,1./60.}; //FIXME
// 			break;
// 		case 4:
// 			co = {1.6, -0.2, 8./315., -1./560.};
// 			cop = {0.8, -0.2, 4./105., -2./560.};//FIXME
// 			break;
// 		case 5:
// 			co = {5./3., -5./21., 5./126., -5./1008., 1./3150.};
// 			cop = {5./6., -5./21., 5./84., -10./1008., 5./6300.};//FIXME
// 			break;
// 	}
// }

void Scalar::loadParms(PropParms *pipar)
	{
		(*pipar).lambda = this->LambdaP();
		(*pipar).massA2 = this->AxionMassSq();
		(*pipar).massA  = this->AxionMass();
		(*pipar).R      = *this->RV();
		(*pipar).Rpp    = this->Rpp();
		(*pipar).Rp     = this->BckGnd()->Rp(*this->zV());
		(*pipar).ct     = *this->zV();

		(*pipar).beta   = this->BckGnd()->ICData().beta;
		(*pipar).n      = this->BckGnd()->DlogCHIlogT(*this->zV());

		(*pipar).Ng     = this->getNg();
		(*pipar).Lap    = this->getLap();
		(*pipar).Lx     = this->NX();
		(*pipar).Ly     = this->NY();
		(*pipar).Lz     = this->NZ();
		(*pipar).Tz     = this->TZ();
		(*pipar).PC     = this->getCO();
		(*pipar).PCp    = this->getCOp();
#ifdef USE_GPU
		(*pipar).PCd    = this->lapCoefficientsGpu();
#else
		(*pipar).PCd    = nullptr;
#endif
		(*pipar).ood2a  = 1./(this->Delta()*this->Delta());
		(*pipar).gamma  = this->BckGnd()->Gamma();
		(*pipar).frw    = this->BckGnd()->Frw();
		(*pipar).dectime= this->BckGnd()->DecTime();
		(*pipar).RPQ    = this->BckGnd()->RPQ();
		(*pipar).nmodes = this->NModes();
		(*pipar).rhsoff = this->BckGnd()->ICData().lme_no_rhs;

		(*pipar).FAT = this->BckGnd()->FAT();
		(*pipar).msa = this->BckGnd()->MAa(); // for paxion			
		(*pipar).cylSponge = static_cast<uint>(this->BckGnd()->ICData().cylSponge);
	}










/*	Follow all the functions written by Javier	*/
/*	These should be rewritten following the
	standards of the library, including logger,
	profiler, vector code, gpu support and
	outside the Scalar class, so it doesn't
	become a massively cluttered object		*/

//----------------------------------------------------------------------
//		AXITON FINDER
//----------------------------------------------------------------------
void	Scalar::writeAXITONlist (double contrastthreshold, void *idxbin, int numaxitons)
{
	LogMsg (VERB_HIGH, "Function writeAXITONlist marked for optimization or removal");
	switch	(precision)
	{
		case	FIELD_DOUBLE:
		{
		}
		break;

		case	FIELD_SINGLE:
		{
			//COMPUTES JAVIER DENSITY MAP AND BINS
			//energymapTheta (static_cast<float>(zzz), index, contbin, numbins); // TEST

			//USES WHATEVER IS IN M2, COMPUTES CONTRAST AND BINS []
			// USE WITH ALEX'FUNCTION
			axitonfinder(static_cast<float>(contrastthreshold), idxbin, numaxitons);
		}
		break;

		default:
		printf("Unrecognized precision\n");
		exit(1);
		break;
	}
}

// READS A DENSITY GRID IN M2 AND SEARCHES FOR LOCAL MAXIMA ABOVE A GIVEN CONTRAST
// RETURNS COORDINATES FOLDED AND UNFOLDED TO A POINTER

template<typename Float>
void	Scalar::axitonfinder(Float contrastthreshold, void *idxbin, int numaxitons)
{
	LogMsg (VERB_HIGH, "Function axitonfinder marked for optimization or removal");

	//array for idx
	size_t ar_local[numaxitons] ;
	//array for contrast comparisons
	Float  ct_local[numaxitons] ;
	// for folding issues
	size_t cues = Nx/shift ;


	for(int i = 0; i < numaxitons ; i++)
	{
		ar_local[i] = 0 ;
		ct_local[i] = 0. ;
	}

	if(fieldType & FIELD_AXION)
	{
		//mCONT assumed normalised // i.e. contrastbin was called before
		Float *mCONT = static_cast<Float*> (m2);
		Float *mTheta = static_cast<Float*> (m);
		//float *mVeloc = static_cast<float*> (v);

		int size = 0 ;
//		size_t iyP, iyM, ixP, ixM;
		size_t fidx ;
		size_t iz, iy, ix ;
		size_t idaux, ixyzAux	;

//		#pragma omp parallel for default(shared) schedule(static)
		for (size_t idx = 0; idx < Nxyz; idx++)
		{
			//size_t ix, iy, iz;
			// ONE CAN USE DENSITY CONTRAST BUT HF FLUCTUATIONS MASK THE AXITONS
			// IT IS PERHAPS GOOD TO USE THE THETA FIELD INSTEAD
				if (mCONT[idx]> contrastthreshold)
				{
					// iz = idx/Nxy ;
					// iy = (idx%Nxy)/Nx ;
					// ix = (idx%Nxy)%Nx ;

					Float val = mCONT[idx];

					iz = idx/Nxy ;
					iy = (idx%Nxy)/Nx ;
					ix = (idx%Nxy)%Nx ;

					if (folded)
					{
						size_t sy = iy/(cues)	;
						size_t iiy = iy - sy*cues;
						fidx = iz*Nxy+ iiy*Nx*shift + ix*shift + sy ;
					}
					else
					{
						fidx = idx;
					}

					if (abs(mTheta[Nxy+fidx]/(*z)) < 3.14)
					continue;

					ixyzAux = (ix+1)%Nx;
					idaux = ixyzAux + iy*Nx+(iz)*Nxy ;
					if (mCONT[idaux] - val < 0)
					continue;

					ixyzAux = (ix-1+Nx)%Nx;
					idaux = ixyzAux + iy*Nx+(iz)*Nxy ;
					if (mCONT[idaux] - val < 0)
					continue;

					ixyzAux = (iy+1)%Nx;
					idaux = ix + ixyzAux*Nx+(iz)*Nxy ;
					if (mCONT[idaux] - val < 0)
					continue;

					ixyzAux = (iy-1+Nx)%Nx;
					idaux = ix + ixyzAux*Nx+(iz)*Nxy ;
					if (mCONT[idaux] - val < 0)
					continue;

					// I CANNOT CHECK THE Z DIRECTION BECAUSE I DO NOT HAVE GHOSTS
					// IN THE CURRENT MPI IMPLEMENTATION
					// I NEVERTHELESS USE THIS WITHOUT MPI
					// CHANGE M2 TO HAVE GHOSTS? FFT, ETC...

					ixyzAux = (iz+1)%Nz;
					idaux = ix + iy*Nx+(ixyzAux)*Nxy ;
					if (mCONT[idaux] - val > 0)
					continue;

					ixyzAux = (iz-1+Nz)%Nz;
					idaux = ix + iy*Nx+(ixyzAux)*Nxy ;
					if (mCONT[idaux] - val > 0)
					continue;

					// IF IT REACHED HERE IT IS REALLY A MAXIMUM OF DENSITY
					// AND HAS A LARGE AMPLITUDE
				//	#pragma omp critical
				//	{
		   				int pos = size;
		   				while (pos > 0 && ct_local[pos - 1] < val)
							{
		      			pos--;
		      			if (pos < numaxitons-1)
								{
									ct_local[pos + 1] = ct_local[pos];
									ar_local[pos + 1] = ar_local[pos];
								}
		   				}
		   				if (size < numaxitons) size++;
		   				if (pos < size)
							{
								ct_local[pos] = val;
								ar_local[pos] = fidx ;
							}
				//	}

				}
		}
	}
	else
	{
		printMpi("axiton finder not available in SAXION mode\n");
		return;
	}

	printMpi("%d axitons: ", numaxitons );
	for(int i = 0; i<numaxitons; i++)
	{
		printMpi("%f(%zu)", ct_local[i], ar_local[i]);
	}
	printMpi("\n");


	for(int i = 0; i < numaxitons ; i++)
	{
		(static_cast<size_t *> (idxbin))[i] = ar_local[i];
	}
	return ;
}
