#include "kernelParms.cuh"
#include "complexGpu.cuh"
#include "utils/index.cuh"
#include "cudaErrors.h"

#include "enum-field.h"

#include "utils/parse.h"

using namespace gpuCu;
using namespace indexHelper;

/* updates im with laplacian from re 
can be used reversely! */

template<typename Float>
static __device__ __forceinline__ void	propagatePaxCoreGpu_LAP(
                                        const uint idx, 
                                        const Float * __restrict__ re, 
                                        Float * __restrict__ im, 
                                        const Float * __restrict__ ood2,
										const Float coefficientScale,
                                        const uint Lx, 
                                        const uint Sf, 
                                        const uint NN)
{
	uint X[3], idxPx, idxPy, idxMx, idxMy, idxPz, idxMz;

	Float lap, re0;

	idx2Vec(idx, X, Lx);

	lap = (Float) 0.;
	re0 = re[idx];

	for (size_t nv=1; nv <= NN; nv++)
	{
		if (X[0] + nv >= Lx)
			idxPx = idx + nv - Lx;
		else
			idxPx = idx + nv;

		if (X[0] < nv)
			idxMx = idx + Lx - nv;
		else
			idxMx = idx - nv;

		if (X[1] + nv >= Lx)
			idxPy = idx + nv*Lx - Sf;
		else
			idxPy = idx + nv*Lx;

		if (X[1] < nv)
			idxMy = idx + Sf - nv*Lx;
		else
			idxMy = idx - nv*Lx;

		idxPz = idx + nv*Sf;
		idxMz = idx - nv*Sf;

        // ood2 contains already the necesary constants
        // including deta
        lap += (re[idxPx] + re[idxMx] + re[idxPy] + re[idxMy] + re[idxPz] + re[idxMz] 
                            - ((Float) 6.)*re0)*ood2[nv-1]*coefficientScale;
	}

	im[idx] += lap;
}

template<typename Float>
__global__ void	propagatePAXKernel_LAP(
                        const Float * __restrict__ m, 
	Float * __restrict__ v,
	const Float * __restrict__ ood2,
	const Float coefficientScale,
                        const uint Lx, 
                        const uint Sf, 
                        const uint Vo, const uint Vf, 
                        const uint NN)
{
	const uint x = threadIdx.x + blockDim.x*blockIdx.x;
	const uint y = threadIdx.y + blockDim.y*blockIdx.y;
	const uint zloc = threadIdx.z + blockDim.z*blockIdx.z;

	if (x >= Lx || y >= Lx)
		return;

	const uint idx = Vo + zloc*Sf + y*Lx + x;

	if	(idx >= Vf)
		return;

	propagatePaxCoreGpu_LAP<Float>(idx, m, v, ood2, coefficientScale, Lx, Sf, NN);
}

/* rotates re,im with position dependent rotation skipping []
iUPS' = [-Lap(UPS)/2mc] + mc/2 () UPS
() = Bessel1(2x)/x-1
 x = |UPS|/sqrt(mc R^2)) */

template<typename Float>
__device__ __forceinline__ Float pax_sqrt(Float x);

template<>
__device__ __forceinline__ float pax_sqrt<float>(float x) {
	return sqrtf(x);
}

template<>
__device__ __forceinline__ double pax_sqrt<double>(double x) {
	return sqrt(x);
}

template<typename Float>
__device__ __forceinline__ Float pax_sin(Float x);

template<>
__device__ __forceinline__ float pax_sin<float>(float x) {
	return sinf(x);
}

template<>
__device__ __forceinline__ double pax_sin<double>(double x) {
	return sin(x);
}

template<typename Float>
__device__ __forceinline__ Float pax_cos(Float x);

template<>
__device__ __forceinline__ float pax_cos<float>(float x) {
	return cosf(x);
}

template<>
__device__ __forceinline__ double pax_cos<double>(double x) {
	return cos(x);
}

template<typename Float>
__device__ __forceinline__ Float pax_j1(Float x);

template<>
__device__ __forceinline__ float pax_j1<float>(float x) {
	return j1f(x);
}

template<>
__device__ __forceinline__ double pax_j1<double>(double x) {
	return j1(x);
}

template<typename Float>
__device__ __forceinline__ void pax_sincos(Float x, Float *s, Float *c);

template<>
__device__ __forceinline__ void pax_sincos<float>(float x, float *s, float *c) {
    __sincosf(x, s, c);
}

template<>
__device__ __forceinline__ void pax_sincos<double>(double x, double *s, double *c) {
    sincos(x, s, c);
}

template<typename Float>
static __device__ __forceinline__ void propagatePaxCoreGpu_POT(
	const uint idx,
	Float * __restrict__ re,
	Float * __restrict__ im,
	const Float mcdth,
	const Float isqrtmcR2, 
    const Float iR2, 
    const Float R3  
) {

    /* 0-version works */
    const Float rho2 = re[idx]*re[idx] + im[idx]*im[idx];
	const Float x = pax_sqrt<Float>(rho2) * isqrtmcR2;
	Float phase;
	if (x > (Float) 0.0){
        // saturating value
		phase = -mcdth*(pax_j1<Float>((Float) 2.0*x)/x - (Float) 1.0);
        // cuadratic approx
        // phase = -mcdth*(-x*x/ ((Float) 2.0));
        // comoving UV stop
        // phase = -mcdth*(-x*x/ ((Float) 2.0) + x*x*x*x);
    }
	else
		phase = (Float) 0.0;
    


    /* version simple 
	const Float rho2 = re[idx]*re[idx] + im[idx]*im[idx];
	Float phase = rho2 * iR2 - rho2*rho2*R3;
    */

    Float s, c;
    pax_sincos<Float>(phase, &s, &c);

	const Float re_t = re[idx]*c - im[idx]*s;
	im[idx] = re[idx]*s + im[idx]*c;
	re[idx] = re_t;
}

template<typename Float>
__global__ void propagatePAXKernel_POT(
	Float * __restrict__ m,
	Float * __restrict__ v,
	const uint Lx,
	const uint Sf,
	const uint Vo,
	const uint Vf,
	const Float mcdth,
	const Float isqrtmcR2, 
	const Float iR2,
	const Float R3
) {
	const uint x = threadIdx.x + blockDim.x*blockIdx.x;
	const uint y = threadIdx.y + blockDim.y*blockIdx.y;
	const uint zloc = threadIdx.z + blockDim.z*blockIdx.z;

	if (x >= Lx || y >= Lx)
		return;

	const uint idx = Vo + zloc*Sf + y*Lx + x;

	if (idx >= Vf)
		return;

	propagatePaxCoreGpu_POT<Float>(idx, m, v, mcdth, isqrtmcR2, iR2, R3);
}

#ifdef USE_GRAV
template<typename Float>
__global__ void rotatePaxionGravityKernel(
	Float *re, Float *im, const Float *grav, const Float coefficient,
	const uint Lx, const uint Sf, const size_t Vo, const size_t Vf)
{
	const uint x = threadIdx.x+blockDim.x*blockIdx.x;
	const uint y = threadIdx.y+blockDim.y*blockIdx.y;
	const uint z = threadIdx.z+blockDim.z*blockIdx.z;
	if (x >= Lx || y >= Lx) return;
	const size_t idx = Vo+z*Sf+y*Lx+x;
	if (idx >= Vf) return;
	Float sine, cosine;
	pax_sincos<Float>(coefficient*grav[idx], &sine, &cosine);
	const Float oldRe = re[idx];
	re[idx] = cosine*oldRe-sine*im[idx];
	im[idx] = sine*oldRe+cosine*im[idx];
}

template<typename Float>
__global__ void updatePaxionGravityMomentumKernel(
	const Float *grav, Float *gravP,
	const Float * __restrict__ coefficients, const Float coefficientScale,
	const Float hubble, const Float step, const uint Lx, const uint Sf,
	const size_t Vo, const size_t Vf, const uint NN)
{
	const uint x = threadIdx.x+blockDim.x*blockIdx.x;
	const uint y = threadIdx.y+blockDim.y*blockIdx.y;
	const uint z = threadIdx.z+blockDim.z*blockIdx.z;
	if (x >= Lx || y >= Lx) return;
	const size_t idx = Vo+z*Sf+y*Lx+x;
	if (idx >= Vf) return;
	const Float center = grav[idx];
	Float lap = Float(0);
	for (uint nv=1; nv<=NN; ++nv)
	{
		const size_t px = x+nv >= Lx ? idx+nv-Lx : idx+nv;
		const size_t mx = x < nv ? idx+Lx-nv : idx-nv;
		const size_t py = y+nv >= Lx ? idx+nv*Lx-Sf : idx+nv*Lx;
		const size_t my = y < nv ? idx+Sf-nv*Lx : idx-nv*Lx;
		const size_t pz = idx+nv*Sf;
		const size_t mz = idx-nv*Sf;
		lap += coefficientScale*coefficients[nv-1]*(grav[px]+grav[mx]+grav[py]+grav[my]
		                                +grav[pz]+grav[mz]-Float(6)*center);
	}
	gravP[idx] += (-Float(4)*hubble*gravP[idx]+lap/Float(3))*step;
}

template<typename Float>
__global__ void updatePaxionGravityFieldKernel(
	Float *grav, const Float *gravP, const Float step,
	const uint Lx, const uint Sf, const size_t Vo, const size_t Vf)
{
	const uint x = threadIdx.x+blockDim.x*blockIdx.x;
	const uint y = threadIdx.y+blockDim.y*blockIdx.y;
	const uint z = threadIdx.z+blockDim.z*blockIdx.z;
	if (x >= Lx || y >= Lx) return;
	const size_t idx = Vo+z*Sf+y*Lx+x;
	if (idx < Vf) grav[idx] += step*gravP[idx];
}
#endif

template<KickDriftType kidi>
void propagatePaxGPU(
    void *m,
    void *v,
    PropParms ppar,
    const double dt,
    const size_t Vo,
    const size_t Vf,
    const FieldPrecision precision,
    const size_t xBlock,
    const size_t yBlock,
    const size_t zBlock,
    cudaStream_t stream
) {
    const uint Lx = static_cast<uint>(ppar.Lx);
    const uint Sf = Lx*Lx;
    const size_t vol = Vf - Vo;

    if (vol == 0)
        return;

	const uint Lz2 = (Vf-Vo)/Sf;
	const uint bx = static_cast<uint>(xBlock == 0 ? 1 : xBlock);
	const uint by = static_cast<uint>(yBlock == 0 ? 1 : yBlock);
	const uint bz = static_cast<uint>(zBlock == 0 ? 1 : zBlock);
	dim3 gridSize((Lx+bx-1)/bx,(Lx+by-1)/by,(Lz2+bz-1)/bz);
	dim3 blockSize(bx,by,bz);

	const uint NN    = ppar.Ng;

    // Integral helper:
	// returns int_ct^{ct+dz} d tau f(ct) (tau/ct)^(-q)
	auto int_power = [](double ct, double dz, double f_now, double q) -> double {
		const double x = dz / ct;

		if (std::abs(1.0 - q) < 1.e-12)
			return f_now * ct * std::log1p(x);

		return f_now * ct *
			(std::pow(1.0 + x, 1.0 - q) - 1.0) / (1.0 - q);
	};

    if constexpr (kidi == KIDI_LAP)
    {
    
        // time integrated
        const double ct   = ppar.ct;
        const double frw = ppar.frw;
        const double n_qcd = -ppar.n;  // n = dlogchi/dlotT
        const double pm = 0.5 * (n_qcd + 2.0) * frw;
        const double mpsi  = ppar.massA*ppar.R;
        const double Dlap = int_power(ct, dt, 1.0/mpsi, pm);
        const double itwomc = ppar.sign * Dlap / 2.0;
        // no time integrated
        // const double itwomc = ppar.sign*dt/(2*ppar.massA*ppar.R);

        switch (precision) 
            {
                case FIELD_SINGLE:
                {
                    propagatePAXKernel_LAP<float>
                        <<<gridSize, blockSize, 0, stream>>>(
                            static_cast<float *>(m),
                            static_cast<float *>(v),
                            static_cast<const float *>(ppar.PCd),
							static_cast<float>(ppar.ood2a*itwomc),
							Lx, Sf, Vo, Vf, NN
                        );
                }
                break;

                case FIELD_DOUBLE:
                {
                    propagatePAXKernel_LAP<double>
                        <<<gridSize, blockSize, 0, stream>>>(
                            static_cast<double *>(m),
                            static_cast<double *>(v),
                            static_cast<const double *>(ppar.PCd),
							ppar.ood2a*itwomc, Lx, Sf, Vo, Vf, NN
                        );
                } 
                break;
                
            }
        

    } 
    
    else if constexpr (kidi == KIDI_POT)
    {
        double mpsi   = ppar.massA*ppar.R;
        double mpsi_V = ppar.FAT ? ppar.msa*ppar.msa*ppar.ood2a/mpsi : mpsi;
        // if (ppar.FAT)
		//     LogMsg(VERB_NORMAL,"PPXGPU mpsi %f mpsiV %f ",mpsi,mpsi_V);

        double mcdth = ppar.sign* 0.5 * dt * mpsi_V ;
        double isqrtmcR2 = 1.0/std::sqrt(2.0 * mpsi_V*ppar.R*ppar.R);
        double iR2 = dt/(8.0*ppar.R*ppar.R) ;
        double R3  = dt * ppar.beta * pow(ppar.R,1.0/3.0);

        switch (precision) 
            {
                case FIELD_SINGLE:
                {
                    float mcdth_f     = (float) mcdth;
                    float isqrtmcR2_f = (float) isqrtmcR2;
                    float fiR2 = (float) iR2;
                    float fR3  = (float) R3 ;

                    propagatePAXKernel_POT<float>
                        <<<gridSize, blockSize, 0, stream>>>(
                            static_cast<float *>(m),
                            static_cast<float *>(v),
                            Lx, Sf, Vo, Vf, mcdth_f, isqrtmcR2_f, fiR2, fR3
                        );
                }
                break;

                case FIELD_DOUBLE:
                {
                    propagatePAXKernel_POT<double>
                        <<<gridSize, blockSize, 0, stream>>>(
                            static_cast<double *>(m),
                            static_cast<double *>(v),
                            Lx, Sf, Vo, Vf, mcdth, isqrtmcR2, iR2, R3
                        );
                }   
                break;
            } 
    }



CudaCheckError();
}

#ifdef USE_GRAV
static inline void paxionGravityLaunchShape(
	const PropParms &ppar, const size_t Vo, const size_t Vf,
	const size_t xBlock, const size_t yBlock, const size_t zBlock,
	dim3 &grid, dim3 &block)
{
	const uint Lx = static_cast<uint>(ppar.Lx);
	const uint Sf = Lx*Lx;
	const uint bx = static_cast<uint>(xBlock == 0 ? 1 : xBlock);
	const uint by = static_cast<uint>(yBlock == 0 ? 1 : yBlock);
	const uint bz = static_cast<uint>(zBlock == 0 ? 1 : zBlock);
	block = dim3(bx,by,bz);
	grid = dim3((Lx+bx-1)/bx, (Lx+by-1)/by,
	            (static_cast<uint>((Vf-Vo)/Sf)+bz-1)/bz);
}

void rotatePaxionGravityGpu(
	void *m, void *v, const void *grav, PropParms ppar, const double dt,
	const size_t Vo, const size_t Vf, const FieldPrecision precision,
	const size_t xBlock, const size_t yBlock, const size_t zBlock,
	cudaStream_t stream)
{
	if (Vo >= Vf) return;
	dim3 grid, block;
	paxionGravityLaunchShape(ppar,Vo,Vf,xBlock,yBlock,zBlock,grid,block);
	const uint Lx=ppar.Lx, Sf=Lx*Lx;
	if (precision == FIELD_DOUBLE)
		rotatePaxionGravityKernel<double><<<grid,block,0,stream>>>(
			static_cast<double *>(m), static_cast<double *>(v),
			static_cast<const double *>(grav), -dt*ppar.massA*ppar.R,
			Lx,Sf,Vo,Vf);
	else
		rotatePaxionGravityKernel<float><<<grid,block,0,stream>>>(
			static_cast<float *>(m), static_cast<float *>(v),
			static_cast<const float *>(grav),
			static_cast<float>(-dt*ppar.massA*ppar.R),Lx,Sf,Vo,Vf);
	CudaCheckError();
}

void updatePaxionGravityMomentumGpu(
	const void *grav, void *gravP, PropParms ppar, const double dz,
	const double c, const size_t Vo, const size_t Vf,
	const FieldPrecision precision, const size_t xBlock,
	const size_t yBlock, const size_t zBlock, cudaStream_t stream)
{
	if (Vo >= Vf) return;
	dim3 grid, block;
	paxionGravityLaunchShape(ppar,Vo,Vf,xBlock,yBlock,zBlock,grid,block);
	const uint Lx=ppar.Lx, Sf=Lx*Lx;
	if (precision == FIELD_DOUBLE)
	{
		updatePaxionGravityMomentumKernel<double><<<grid,block,0,stream>>>(
			static_cast<const double *>(grav),static_cast<double *>(gravP),
			static_cast<const double *>(ppar.PCd),ppar.ood2a,ppar.Rp,dz*c,
			Lx,Sf,Vo,Vf,ppar.Ng);
	}
	else
	{
		updatePaxionGravityMomentumKernel<float><<<grid,block,0,stream>>>(
			static_cast<const float *>(grav),static_cast<float *>(gravP),
			static_cast<const float *>(ppar.PCd),static_cast<float>(ppar.ood2a),
			static_cast<float>(ppar.Rp),
			static_cast<float>(dz*c),Lx,Sf,Vo,Vf,ppar.Ng);
	}
	CudaCheckError();
}

void updatePaxionGravityFieldGpu(
	void *grav, const void *gravP, PropParms ppar, const double dz, const double d,
	const size_t Vo, const size_t Vf, const FieldPrecision precision,
	const size_t xBlock, const size_t yBlock, const size_t zBlock,
	cudaStream_t stream)
{
	if (Vo >= Vf) return;
	dim3 grid, block;
	paxionGravityLaunchShape(ppar,Vo,Vf,xBlock,yBlock,zBlock,grid,block);
	const uint Lx=ppar.Lx, Sf=Lx*Lx;
	if (precision == FIELD_DOUBLE)
		updatePaxionGravityFieldKernel<double><<<grid,block,0,stream>>>(
			static_cast<double *>(grav),static_cast<const double *>(gravP),
			dz*d,Lx,Sf,Vo,Vf);
	else
		updatePaxionGravityFieldKernel<float><<<grid,block,0,stream>>>(
			static_cast<float *>(grav),static_cast<const float *>(gravP),
			static_cast<float>(dz*d),Lx,Sf,Vo,Vf);
	CudaCheckError();
}
#endif

template void propagatePaxGPU<AxionEnum::KIDI_LAP>(
    void*, void*, AxionEnum::PropParms_v,
    double, size_t, size_t, AxionEnum::FieldPrecision_s,
    size_t, size_t, size_t, cudaStream_t
);

template void propagatePaxGPU<AxionEnum::KIDI_POT>(
    void*, void*, AxionEnum::PropParms_v,
    double, size_t, size_t, AxionEnum::FieldPrecision_s,
    size_t, size_t, size_t, cudaStream_t
);
