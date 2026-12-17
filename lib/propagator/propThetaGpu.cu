#include "kernelParms.cuh"
#include "complexGpu.cuh"
#include "utils/index.cuh"
#include "cudaErrors.h"

#include "enum-field.h"

//#include "scalar/varNQCD.h"
#include "utils/parse.h"

using namespace gpuCu;
using namespace indexHelper;

#define	TwoPi	(2.*M_PI)

__device__ __constant__ bool modAtanGpu;

template<typename Float>
static __device__ __forceinline__ Float modPi (const Float x, const Float OneOvPi, const Float TwoPiZ)
{
	/* Full reduction into [-pi R, pi R).  Unlike the old implementation,
	 * this remains correct when x crosses more than one period. */
	const Float periods = floor(static_cast<Float>(0.5)*x*OneOvPi + static_cast<Float>(0.5));
	return x - periods*TwoPiZ;
}

template<typename Float>
static __device__ __forceinline__ Float modDistance (const Float x, const Float OneOvPi, const Float TwoPiZ)
{
	if (!modAtanGpu)
		return modPi(x, OneOvPi, TwoPiZ);

	const Float angle = x*OneOvPi*static_cast<Float>(M_PI);
	return atan2(sin(angle), cos(angle))*TwoPiZ/static_cast<Float>(TwoPi);
}

template<typename Float, const bool wMod>
static __device__ __forceinline__ void	updateMThetaCoreGpu(const uint idx, Float * __restrict__ m, Float * __restrict__ v, Float * __restrict__ m2, const Float zQ, const Float iz,
							      const Float dzc, const Float dzd, void  *ood2, const uint Lx, const uint Sf, const uint NN, const Float zP, const Float tPz)
{
	m[idx] = m[idx] + v[idx - NN*Sf]*dzd;
}



template<typename Float, const bool wMod>
static __device__ __forceinline__ void	updateVThetaCoreGpu(const uint idx, const Float * __restrict__ m, Float * __restrict__ v, Float * __restrict__ m2, const Float zQ, const Float Rpp, const Float iz,
							      const Float dzc, const Float dzd, void  *ood2, const uint Lx, const uint Sf, const uint NN, const Float zP, const Float tPz)
{
	uint X[3], idxPx, idxPy, idxMx, idxMy, idxPz, idxMz;

	Float mel, a, tmp;

	idx2Vec(idx, X, Lx);

	mel = (Float) 0.;
	tmp = m[idx];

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

		if (wMod) {
			mel += (modDistance(m[idxPx] - tmp, zP, tPz) + modDistance(m[idxMx] - tmp, zP, tPz) +
			        modDistance(m[idxPy] - tmp, zP, tPz) + modDistance(m[idxMy] - tmp, zP, tPz) +
			        modDistance(m[idxPz] - tmp, zP, tPz) + modDistance(m[idxMz] - tmp, zP, tPz))*static_cast<Float*>(ood2)[nv-1];
		} else
			mel += (m[idxPx] + m[idxMx] + m[idxPy] + m[idxMy] + m[idxPz] + m[idxMz] - ((Float) 6.)*tmp)*static_cast<Float*>(ood2)[nv-1];
	}
	a = mel - zQ*sin(tmp*iz) + Rpp*tmp;

	mel = v[idx - NN*Sf];
	mel += a*dzc;
	v[idx - NN*Sf] = mel;
	//UP TO THIS POINT THE FUNCTION IS THE SAME AS PROPAGATOR, BUT WE DO NOT COPY ON M2
	//mel *= dzd;
	//tmp += mel;
	//if (wMod)
	//	m2[idx] = modPi(tmp, zP, tPz);
	//else
	//	m2[idx] = tmp;
}


template<typename Float, const bool wMod>
static __device__ __forceinline__ void	propagateThetaCoreGpu(const uint idx, const Float * __restrict__ m, Float * __restrict__ v, Float * __restrict__ m2, const Float zQ, const Float Rpp, const Float iz,
							      const Float dzc, const Float dzd, void  *ood2, const uint Lx, const uint Sf, const uint NN, const Float zP, const Float tPz)
{
	uint X[3], idxPx, idxPy, idxMx, idxMy, idxPz, idxMz;

	Float mel, a, tmp;

	idx2Vec(idx, X, Lx);

	mel = (Float) 0.;
	tmp = m[idx];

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

		if (wMod) {
			mel += (modDistance(m[idxPx] - tmp, zP, tPz) + modDistance(m[idxMx] - tmp, zP, tPz) +
			        modDistance(m[idxPy] - tmp, zP, tPz) + modDistance(m[idxMy] - tmp, zP, tPz) +
			        modDistance(m[idxPz] - tmp, zP, tPz) + modDistance(m[idxMz] - tmp, zP, tPz))*static_cast<Float*>(ood2)[nv-1];
		} else
			mel += (m[idxPx] + m[idxMx] + m[idxPy] + m[idxMy] + m[idxPz] + m[idxMz] - ((Float) 6.)*tmp)*static_cast<Float*>(ood2)[nv-1];
	}
	a = mel - zQ*sin(tmp*iz) + Rpp*tmp;

	mel = v[idx - NN*Sf];
	mel += a*dzc;
	v[idx - NN*Sf] = mel;
	mel *= dzd;
	tmp += mel;
	m2[idx] = tmp;
}

template<typename Float, const bool wMod>
__global__ void	updateVThetaKernel(const Float * __restrict__ m, Float * __restrict__ v, Float * __restrict__ m2, const Float zQ, const Float Rpp, const Float dzc, const Float dzd,
				     void *ood2, const Float iz, const uint Lx, const uint Sf, const uint Vo, const uint Vf, const uint NN, const Float zP=0, const Float tPz=0)
{
	//uint idx = Vo + (threadIdx.x + blockDim.x*(blockIdx.x + gridDim.x*blockIdx.y));
	uint idx = Vo + (threadIdx.x + blockDim.x*blockIdx.x) + Sf*(threadIdx.y + blockDim.y*blockIdx.y);

	if	(idx >= Vf)
		return;

	updateVThetaCoreGpu<Float,wMod>(idx, m, v, m2, zQ, Rpp, iz, dzc, dzd, ood2, Lx, Sf, NN, zP, tPz);
}

template<typename Float, const bool wMod>
__global__ void	updateMThetaKernel(Float * __restrict__ m, Float * __restrict__ v, Float * __restrict__ m2, const Float zQ, const Float dzc, const Float dzd,
				     void *ood2, const Float iz, const uint Lx, const uint Sf, const uint Vo, const uint Vf, const uint NN, const Float zP=0, const Float tPz=0)
{
	//uint idx = Vo + (threadIdx.x + blockDim.x*(blockIdx.x + gridDim.x*blockIdx.y));
	uint idx = Vo + (threadIdx.x + blockDim.x*blockIdx.x) + Sf*(threadIdx.y + blockDim.y*blockIdx.y);

	if	(idx >= Vf)
		return;

	updateMThetaCoreGpu<Float,wMod>(idx, m, v, m2, zQ, iz, dzc, dzd, ood2, Lx, Sf, NN, zP, tPz);
}

#ifdef USE_GRAV
template<typename Float, const bool wMod>
__global__ void updateVThetaGravityKernel(
	const Float * __restrict__ m, Float * __restrict__ v,
	const Float * __restrict__ grav, Float * __restrict__ gravP,
	const Float zQ, const Float Rpp, const Float hubble, const Float xi,
	const Float dzc, const Float invR, const Float * __restrict__ lapCoeff,
	const Float lapScale,
	const uint Lx, const uint Sf, const uint Vo, const uint Vf, const uint NN,
	const Float oneOvPi=0, const Float twoPiR=0)
{
	const uint idx = Vo + (threadIdx.x + blockDim.x*blockIdx.x) +
	                 Sf*(threadIdx.y + blockDim.y*blockIdx.y);
	if (idx >= Vf)
		return;

	uint X[3];
	idx2Vec(idx, X, Lx);
	const Float centerM = m[idx];
	const Float centerG = grav[idx];
	Float lapM = 0;
	Float lapG = 0;
	for (uint nv=1; nv<=NN; ++nv)
	{
		const uint px = X[0]+nv >= Lx ? idx+nv-Lx : idx+nv;
		const uint mx = X[0] < nv ? idx+Lx-nv : idx-nv;
		const uint py = X[1]+nv >= Lx ? idx+nv*Lx-Sf : idx+nv*Lx;
		const uint my = X[1] < nv ? idx+Sf-nv*Lx : idx-nv*Lx;
		const uint pz = idx+nv*Sf;
		const uint mz = idx-nv*Sf;
		if (wMod)
			lapM += (modDistance(m[px]-centerM, oneOvPi, twoPiR) +
			         modDistance(m[mx]-centerM, oneOvPi, twoPiR) +
			         modDistance(m[py]-centerM, oneOvPi, twoPiR) +
			         modDistance(m[my]-centerM, oneOvPi, twoPiR) +
			         modDistance(m[pz]-centerM, oneOvPi, twoPiR) +
			         modDistance(m[mz]-centerM, oneOvPi, twoPiR))*lapCoeff[nv-1];
		else
			lapM += (m[px]+m[mx]+m[py]+m[my]+m[pz]+m[mz]-Float(6)*centerM)*lapCoeff[nv-1];
		lapG += (grav[px]+grav[mx]+grav[py]+grav[my]+grav[pz]+grav[mz]-Float(6)*centerG)*lapCoeff[nv-1];
	}
	lapM *= lapScale;
	lapG *= lapScale;

	const uint vIdx = idx-NN*Sf;
	const Float phiP = gravP[idx];
	/* Radiation constraint and first-order Newtonian-gauge equations:
	 * dT/T = -lap(Phi)/(6 H^2) + Phi'/(2 H) + Phi/2,
	 * Phi'' = -4 H Phi' + lap(Phi)/3. */
	const Float temperature = hubble != Float(0)
		? -lapG/(Float(6)*hubble*hubble) + phiP/(Float(2)*hubble) + centerG/Float(2)
		: centerG/Float(2);
	const Float acceleration = (Float(1)-Float(4)*centerG)*lapM
		- Float(4)*phiP*(v[vIdx]-hubble*centerM)
		- zQ*sin(centerM*invR)*(Float(1)+xi*temperature-Float(2)*centerG)
		+ Rpp*centerM;
	v[vIdx] += acceleration*dzc;
	gravP[idx] += (-Float(4)*hubble*phiP + lapG/Float(3))*dzc;
}

template<typename Float>
__global__ void updateMThetaGravityKernel(
	Float * __restrict__ m, const Float * __restrict__ v,
	Float * __restrict__ grav, const Float * __restrict__ gravP,
	const Float dzd, const uint Sf, const uint Vo, const uint Vf, const uint NN)
{
	const uint idx = Vo + (threadIdx.x + blockDim.x*blockIdx.x) +
	                 Sf*(threadIdx.y + blockDim.y*blockIdx.y);
	if (idx >= Vf)
		return;
	m[idx] += v[idx-NN*Sf]*dzd;
	grav[idx] += gravP[idx]*dzd;
}

template<typename Float, const bool wMod>
__global__ void updateVThetaAngularGravityKernel(
	const Float * __restrict__ q, Float * __restrict__ v,
	const Float * __restrict__ grav, Float * __restrict__ gravP,
	const Float massR2, const Float hubble, const Float xi, const Float h,
	const Float potentialSign, const Float * __restrict__ lapCoeff,
	const Float lapScale,
	const uint Lx, const uint Sf, const uint Vo, const uint Vf, const uint NN)
{
	const uint idx=Vo+(threadIdx.x+blockDim.x*blockIdx.x)+Sf*(threadIdx.y+blockDim.y*blockIdx.y);
	if (idx>=Vf) return;
	uint X[3]; idx2Vec(idx,X,Lx);
	const Float qc=q[idx], phi=grav[idx], phiP=gravP[idx];
	Float lapQ=0, lapG=0;
	for (uint nv=1; nv<=NN; ++nv)
	{
		const uint px=X[0]+nv>=Lx?idx+nv-Lx:idx+nv;
		const uint mx=X[0]<nv?idx+Lx-nv:idx-nv;
		const uint py=X[1]+nv>=Lx?idx+nv*Lx-Sf:idx+nv*Lx;
		const uint my=X[1]<nv?idx+Sf-nv*Lx:idx-nv*Lx;
		const uint pz=idx+nv*Sf, mz=idx-nv*Sf;
		if (wMod)
		{
			const Float invPi=static_cast<Float>(M_1_PI), twoPi=static_cast<Float>(TwoPi);
			lapQ += (modDistance(q[px]-qc,invPi,twoPi)+modDistance(q[mx]-qc,invPi,twoPi)
			        +modDistance(q[py]-qc,invPi,twoPi)+modDistance(q[my]-qc,invPi,twoPi)
			        +modDistance(q[pz]-qc,invPi,twoPi)+modDistance(q[mz]-qc,invPi,twoPi))*lapCoeff[nv-1];
		}
		else
			lapQ += (q[px]+q[mx]+q[py]+q[my]+q[pz]+q[mz]-Float(6)*qc)*lapCoeff[nv-1];
		lapG += (grav[px]+grav[mx]+grav[py]+grav[my]+grav[pz]+grav[mz]-Float(6)*phi)*lapCoeff[nv-1];
	}
	lapQ *= lapScale;
	lapG *= lapScale;
	const Float temperature=hubble!=Float(0)
		? -lapG/(Float(6)*hubble*hubble)+phiP/(Float(2)*hubble)+phi/Float(2)
		: phi/Float(2);
	const Float force=(Float(1)-Float(4)*phi)*lapQ
		-massR2*potentialSign*sin(qc)*(Float(1)+xi*temperature-Float(2)*phi);
	const Float gamma=Float(2)*hubble+Float(4)*phiP;
	const uint vi=idx-NN*Sf;
	v[vi]=(v[vi]*(Float(1)-Float(.5)*h*gamma)+h*force)/(Float(1)+Float(.5)*h*gamma);
	gravP[idx] += (-Float(4)*hubble*phiP+lapG/Float(3))*h;
}
#endif


template<typename Float, const bool wMod>
__global__ void	propagateThetaKernel(const Float * __restrict__ m, Float * __restrict__ v, Float * __restrict__ m2, const Float zQ, const Float Rpp, const Float dzc, const Float dzd,
				     void *ood2, const Float iz, const uint Lx, const uint Sf, const uint Vo, const uint Vf, const uint NN, const Float zP=0, const Float tPz=0)
{
	//uint idx = Vo + (threadIdx.x + blockDim.x*(blockIdx.x + gridDim.x*blockIdx.y));
	uint idx = Vo + (threadIdx.x + blockDim.x*blockIdx.x) + Sf*(threadIdx.y + blockDim.y*blockIdx.y);

	if	(idx >= Vf)
		return;

	propagateThetaCoreGpu<Float,wMod>(idx, m, v, m2, zQ, Rpp, iz, dzc, dzd, ood2, Lx, Sf, NN, zP, tPz);
}

void	updateVThNmdGpu(const void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
	const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock, cudaStream_t &stream)
{
	const uint Lx    = ppar.Lx;

	#define	BLSIZE 256
	const uint Lz2 = (Vf-Vo)/(Lx*Lx);
	dim3 gridSize((Lx*Lx+BLSIZE-1)/BLSIZE,Lz2,1);
	dim3 blockSize(BLSIZE,1,1);

	const uint NN    = ppar.Ng;
	void *ood2;
	cudaMalloc(&ood2, NN*sizeof(double));

	if (precision == FIELD_DOUBLE)
	{
		const double dzc  = dz*c;
		const double dzd  = dz*d;
		const double zR   = ppar.R;
		const double zQ   = ppar.massA2*zR*zR*zR;
		const double Rpp  = ppar.Rpp;
		const double iZ   = 1./zR;
		double aux[NN];
		for (int i =0; i<NN; i++)
						aux[i] = (double) ((ppar.PC)[i]*ppar.ood2a);
		cudaMemcpy(ood2,aux,NN*sizeof(double),cudaMemcpyHostToDevice);
		updateVThetaKernel<double,false><<<gridSize,blockSize,0,stream>>>((const double *) m, (double *) v, (double *) m2, zQ, Rpp, dzc, dzd, ood2, iZ, Lx, Lx*Lx, Vo, Vf, NN);
	}
	else if (precision == FIELD_SINGLE)
	{
		const float dzc = dz*c;
		const float dzd = dz*d;
		const float zR = ppar.R;
		const float zQ = (float) (ppar.massA2*zR*zR*zR);
		const float Rpp  = (float) ppar.Rpp;
		const float iZ   = 1./zR;
		float aux[NN];
		for (int i =0; i<NN; i++)
			aux[i] = (float) ((ppar.PC)[i]*ppar.ood2a);
		cudaMemcpy(ood2,aux,NN*sizeof(float),cudaMemcpyHostToDevice);

		updateVThetaKernel<float, false><<<gridSize,blockSize,0,stream>>>((const float *) m, (float *) v, (float *) m2, zQ, Rpp, dzc, dzd, ood2, iZ, Lx, Lx*Lx, Vo, Vf, NN);
	}
	cudaFree(ood2);
	CudaCheckError();
}

void	updateMThGpu(void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
	const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock, cudaStream_t &stream)
{
	const uint Lx    = ppar.Lx;

	#define	BLSIZE 256
	const uint Lz2 = (Vf-Vo)/(Lx*Lx);
	dim3 gridSize((Lx*Lx+BLSIZE-1)/BLSIZE,Lz2,1);
	dim3 blockSize(BLSIZE,1,1);

	const uint NN    = ppar.Ng;
	void *ood2;
	cudaMalloc(&ood2, NN*sizeof(double));

	if (precision == FIELD_DOUBLE)
	{
		const double dzc  = dz*c;
		const double dzd  = dz*d;
		const double zR   = ppar.R;
		const double zQ   = ppar.massA2*zR*zR*zR;
		const double Rpp  = ppar.Rpp;
		const double iZ   = 1./zR;
		double aux[NN];
		for (int i =0; i<NN; i++)
						aux[i] = (double) ((ppar.PC)[i]*ppar.ood2a);
		cudaMemcpy(ood2,aux,NN*sizeof(double),cudaMemcpyHostToDevice);
		updateMThetaKernel<double,false><<<gridSize,blockSize,0,stream>>>((double *) m, (double *) v, (double *) m2, zQ, dzc, dzd, ood2, iZ, Lx, Lx*Lx, Vo, Vf, NN);
	}
	else if (precision == FIELD_SINGLE)
	{
		const float dzc = dz*c;
		const float dzd = dz*d;
		const float zR = ppar.R;
		const float zQ = (float) (ppar.massA2*zR*zR*zR);
		const float Rpp  = (float) ppar.Rpp;
		const float iZ   = 1./zR;
		float aux[NN];
		for (int i =0; i<NN; i++)
			aux[i] = (float) ((ppar.PC)[i]*ppar.ood2a);
		cudaMemcpy(ood2,aux,NN*sizeof(float),cudaMemcpyHostToDevice);

		updateMThetaKernel<float, false><<<gridSize,blockSize,0,stream>>>((float *) m, (float *) v, (float *) m2, zQ, dzc, dzd, ood2, iZ, Lx, Lx*Lx, Vo, Vf, NN);
	}
	cudaFree(ood2);
	CudaCheckError();
}



void	propThNmdGpu(const void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
	const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock, cudaStream_t &stream)
{
	const uint Lx    = ppar.Lx;

	#define	BLSIZE 256
	const uint Lz2 = (Vf-Vo)/(Lx*Lx);
	dim3 gridSize((Lx*Lx+BLSIZE-1)/BLSIZE,Lz2,1);
	dim3 blockSize(BLSIZE,1,1);

	const uint NN    = ppar.Ng;
	void *ood2;
	cudaMalloc(&ood2, NN*sizeof(double));

	if (precision == FIELD_DOUBLE)
	{
		const double dzc  = dz*c;
		const double dzd  = dz*d;
		const double zR   = ppar.R;
		const double zQ   = ppar.massA2*zR*zR*zR;
		const double Rpp  = ppar.Rpp;
		const double iZ   = 1./zR;
		double aux[NN];
		for (int i =0; i<NN; i++)
						aux[i] = (double) ((ppar.PC)[i]*ppar.ood2a);
		cudaMemcpy(ood2,aux,NN*sizeof(double),cudaMemcpyHostToDevice);
		propagateThetaKernel<double,false><<<gridSize,blockSize,0,stream>>>((const double *) m, (double *) v, (double *) m2, zQ, Rpp, dzc, dzd, ood2, iZ, Lx, Lx*Lx, Vo, Vf, NN);
	}
	else if (precision == FIELD_SINGLE)
	{
		const float dzc = dz*c;
		const float dzd = dz*d;
		const float zR = ppar.R;
		const float zQ = (float) (ppar.massA2*zR*zR*zR);
		const float Rpp  = (float) ppar.Rpp;
		const float iZ   = 1./zR;
		float aux[NN];
		for (int i =0; i<NN; i++)
			aux[i] = (float) ((ppar.PC)[i]*ppar.ood2a);
		cudaMemcpy(ood2,aux,NN*sizeof(float),cudaMemcpyHostToDevice);

		propagateThetaKernel<float, false><<<gridSize,blockSize,0,stream>>>((const float *) m, (float *) v, (float *) m2, zQ, Rpp, dzc, dzd, ood2, iZ, Lx, Lx*Lx, Vo, Vf, NN);
	}
	cudaFree(ood2);
	CudaCheckError();
}



void	updateVThModGpu(const void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
	const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock, cudaStream_t &stream)
{
	const uint Lx    = ppar.Lx;
	const uint Sf  = Lx*Lx;
	const uint Lz2 = (Vf-Vo)/Sf;
//	dim3 gridSize((Lx*Lx+BLSIZE-1)/BLSIZE,Lz2,1);
//	dim3 blockSize(BLSIZE,1,1);
	dim3 gridSize((Sf+xBlock-1)/xBlock,(Lz2+yBlock-1)/yBlock,1);
	dim3 blockSize(xBlock,yBlock,1);

	const uint NN    = ppar.Ng;
	void *ood2;
	cudaMalloc(&ood2, NN*sizeof(double));

	if (precision == FIELD_DOUBLE)
	{
		const double dzc  = dz*c;
		const double dzd  = dz*d;
		const double zR   = ppar.R;
		const double zQ   = ppar.massA2*zR*zR*zR;
		const double Rpp  = ppar.Rpp;
		const double iZ   = 1./zR;
		const double tPz  = 2.*M_PI*zR;
		double aux[NN];
		for (int i =0; i<NN; i++)
						aux[i] = (double) ((ppar.PC)[i]*ppar.ood2a);
		cudaMemcpy(ood2,aux,NN*sizeof(double),cudaMemcpyHostToDevice);
		updateVThetaKernel<double,true><<<gridSize,blockSize,0,stream>>>((const double*) m, (double*) v, (double*) m2, zQ, Rpp, dzc, dzd, ood2, iZ, Lx, Lx*Lx, Vo, Vf, NN, M_1_PI*iZ, tPz);
	}
	else if (precision == FIELD_SINGLE)
	{
		const float dzc = dz*c;
		const float dzd = dz*d;
		const float zR = ppar.R;
		const float zQ = (float) (ppar.massA2*zR*zR*zR);
		const float Rpp  = (float) ppar.Rpp;
		const float iZ   = 1./zR;
		const float tPz  = 2.*M_PI*zR;
		float aux[NN];
		for (int i =0; i<NN; i++)
			aux[i] = (float) ((ppar.PC)[i]*ppar.ood2a);
		cudaMemcpy(ood2,aux,NN*sizeof(float),cudaMemcpyHostToDevice);
		updateVThetaKernel<float, true><<<gridSize,blockSize,0,stream>>>((const float *) m, (float *) v, (float *) m2, zQ, Rpp, dzc, dzd, ood2, iZ, Lx, Lx*Lx, Vo, Vf, NN, M_1_PI*iZ, tPz);
	}
}



void	propThModGpu(const void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
	const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock, cudaStream_t &stream)
{
	const uint Lx    = ppar.Lx;
	const uint Sf  = Lx*Lx;
	const uint Lz2 = (Vf-Vo)/Sf;
//	dim3 gridSize((Lx*Lx+BLSIZE-1)/BLSIZE,Lz2,1);
//	dim3 blockSize(BLSIZE,1,1);
	dim3 gridSize((Sf+xBlock-1)/xBlock,(Lz2+yBlock-1)/yBlock,1);
	dim3 blockSize(xBlock,yBlock,1);

	const uint NN    = ppar.Ng;
	void *ood2;
	cudaMalloc(&ood2, NN*sizeof(double));

	if (precision == FIELD_DOUBLE)
	{
		const double dzc  = dz*c;
		const double dzd  = dz*d;
		const double zR   = ppar.R;
		const double zQ   = ppar.massA2*zR*zR*zR;
		const double Rpp  = ppar.Rpp;
		const double iZ   = 1./zR;
		const double tPz  = 2.*M_PI*zR;
		double aux[NN];
		for (int i =0; i<NN; i++)
						aux[i] = (double) ((ppar.PC)[i]*ppar.ood2a);
		cudaMemcpy(ood2,aux,NN*sizeof(double),cudaMemcpyHostToDevice);
		propagateThetaKernel<double,true><<<gridSize,blockSize,0,stream>>>((const double*) m, (double*) v, (double*) m2, zQ, Rpp, dzc, dzd, ood2, iZ, Lx, Lx*Lx, Vo, Vf, NN, M_1_PI*iZ, tPz);
	}
	else if (precision == FIELD_SINGLE)
	{
		const float dzc = dz*c;
		const float dzd = dz*d;
		const float zR = ppar.R;
		const float zQ = (float) (ppar.massA2*zR*zR*zR);
		const float Rpp  = (float) ppar.Rpp;
		const float iZ   = 1./zR;
		const float tPz  = 2.*M_PI*zR;
		float aux[NN];
		for (int i =0; i<NN; i++)
			aux[i] = (float) ((ppar.PC)[i]*ppar.ood2a);
		cudaMemcpy(ood2,aux,NN*sizeof(float),cudaMemcpyHostToDevice);
		propagateThetaKernel<float, true><<<gridSize,blockSize,0,stream>>>((const float *) m, (float *) v, (float *) m2, zQ, Rpp, dzc, dzd, ood2, iZ, Lx, Lx*Lx, Vo, Vf, NN, M_1_PI*iZ, tPz);
	}
}

#ifdef USE_GRAV
void updateVThetaGravityGpu(const void * __restrict__ m, void * __restrict__ v,
	void * __restrict__ grav, void * __restrict__ grav_p, PropParms ppar,
	const double dz, const double c, const uint Vo, const uint Vf,
	FieldPrecision precision, cudaStream_t &stream, const bool wMod)
{
	if (Vo >= Vf)
		return;
	constexpr uint block = 256;
	const uint Lx = ppar.Lx;
	const uint Sf = Lx*Lx;
	dim3 grid((Sf+block-1)/block, (Vf-Vo)/Sf, 1);
	dim3 threads(block,1,1);
	if (precision == FIELD_DOUBLE)
	{
		if (wMod)
			updateVThetaGravityKernel<double,true><<<grid,threads,0,stream>>>(
				static_cast<const double *>(m), static_cast<double *>(v),
				static_cast<const double *>(grav), static_cast<double *>(grav_p),
				ppar.massA2*ppar.R*ppar.R*ppar.R, ppar.Rpp, ppar.Rp, ppar.n,
				dz*c, 1.0/ppar.R, static_cast<const double *>(ppar.PCd), ppar.ood2a,
				Lx, Sf, Vo, Vf, ppar.Ng,
				M_1_PI/ppar.R, 2.0*M_PI*ppar.R);
		else
			updateVThetaGravityKernel<double,false><<<grid,threads,0,stream>>>(
				static_cast<const double *>(m), static_cast<double *>(v),
				static_cast<const double *>(grav), static_cast<double *>(grav_p),
				ppar.massA2*ppar.R*ppar.R*ppar.R, ppar.Rpp, ppar.Rp, ppar.n,
				dz*c, 1.0/ppar.R, static_cast<const double *>(ppar.PCd), ppar.ood2a,
				Lx, Sf, Vo, Vf, ppar.Ng);
	}
	else
	{
		if (wMod)
			updateVThetaGravityKernel<float,true><<<grid,threads,0,stream>>>(
				static_cast<const float *>(m), static_cast<float *>(v),
				static_cast<const float *>(grav), static_cast<float *>(grav_p),
				ppar.massA2*ppar.R*ppar.R*ppar.R, ppar.Rpp, ppar.Rp, ppar.n,
				dz*c, 1.0/ppar.R, static_cast<const float *>(ppar.PCd),
				static_cast<float>(ppar.ood2a), Lx, Sf, Vo, Vf, ppar.Ng,
				M_1_PI/ppar.R, 2.0*M_PI*ppar.R);
		else
			updateVThetaGravityKernel<float,false><<<grid,threads,0,stream>>>(
				static_cast<const float *>(m), static_cast<float *>(v),
				static_cast<const float *>(grav), static_cast<float *>(grav_p),
				ppar.massA2*ppar.R*ppar.R*ppar.R, ppar.Rpp, ppar.Rp, ppar.n,
				dz*c, 1.0/ppar.R, static_cast<const float *>(ppar.PCd),
				static_cast<float>(ppar.ood2a), Lx, Sf, Vo, Vf, ppar.Ng);
	}
	CudaCheckError();
}

void updateVThetaAngularGravityGpu(const void * __restrict__ m, void * __restrict__ v,
	void * __restrict__ grav, void * __restrict__ grav_p, PropParms ppar,
	const double dz, const double c, const uint Vo, const uint Vf,
	FieldPrecision precision, cudaStream_t &stream, const bool wMod, const int thetaShift)
{
	if (Vo>=Vf) return;
	constexpr uint block=256;
	const uint Lx=ppar.Lx, Sf=Lx*Lx;
	dim3 grid((Sf+block-1)/block,(Vf-Vo)/Sf,1), threads(block,1,1);
	const double sign=(std::abs(thetaShift)%2)?-1.0:1.0;
	if (precision==FIELD_DOUBLE)
	{
		if(wMod) updateVThetaAngularGravityKernel<double,true><<<grid,threads,0,stream>>>(
			static_cast<const double*>(m),static_cast<double*>(v),static_cast<const double*>(grav),static_cast<double*>(grav_p),
			ppar.massA2*ppar.R*ppar.R,ppar.Rp,ppar.n,dz*c,sign,
			static_cast<const double*>(ppar.PCd),ppar.ood2a,Lx,Sf,Vo,Vf,ppar.Ng);
		else updateVThetaAngularGravityKernel<double,false><<<grid,threads,0,stream>>>(
			static_cast<const double*>(m),static_cast<double*>(v),static_cast<const double*>(grav),static_cast<double*>(grav_p),
			ppar.massA2*ppar.R*ppar.R,ppar.Rp,ppar.n,dz*c,sign,
			static_cast<const double*>(ppar.PCd),ppar.ood2a,Lx,Sf,Vo,Vf,ppar.Ng);
	}
	else
	{
		if(wMod) updateVThetaAngularGravityKernel<float,true><<<grid,threads,0,stream>>>(
			static_cast<const float*>(m),static_cast<float*>(v),static_cast<const float*>(grav),static_cast<float*>(grav_p),
			static_cast<float>(ppar.massA2*ppar.R*ppar.R),static_cast<float>(ppar.Rp),static_cast<float>(ppar.n),static_cast<float>(dz*c),static_cast<float>(sign),static_cast<const float*>(ppar.PCd),static_cast<float>(ppar.ood2a),Lx,Sf,Vo,Vf,ppar.Ng);
		else updateVThetaAngularGravityKernel<float,false><<<grid,threads,0,stream>>>(
			static_cast<const float*>(m),static_cast<float*>(v),static_cast<const float*>(grav),static_cast<float*>(grav_p),
			static_cast<float>(ppar.massA2*ppar.R*ppar.R),static_cast<float>(ppar.Rp),static_cast<float>(ppar.n),static_cast<float>(dz*c),static_cast<float>(sign),static_cast<const float*>(ppar.PCd),static_cast<float>(ppar.ood2a),Lx,Sf,Vo,Vf,ppar.Ng);
	}
	CudaCheckError();
}

void updateMThetaGravityGpu(void * __restrict__ m, void * __restrict__ v,
	void * __restrict__ grav, void * __restrict__ grav_p, PropParms ppar,
	const double dz, const double d, const uint Vo, const uint Vf,
	FieldPrecision precision, cudaStream_t &stream)
{
	if (Vo >= Vf)
		return;
	constexpr uint block = 256;
	const uint Sf = ppar.Lx*ppar.Lx;
	dim3 grid((Sf+block-1)/block, (Vf-Vo)/Sf, 1);
	dim3 threads(block,1,1);
	if (precision == FIELD_DOUBLE)
		updateMThetaGravityKernel<double><<<grid,threads,0,stream>>>(
			static_cast<double *>(m), static_cast<const double *>(v),
			static_cast<double *>(grav), static_cast<const double *>(grav_p),
			dz*d, Sf, Vo, Vf, ppar.Ng);
	else
		updateMThetaGravityKernel<float><<<grid,threads,0,stream>>>(
			static_cast<float *>(m), static_cast<const float *>(v),
			static_cast<float *>(grav), static_cast<const float *>(grav_p),
			static_cast<float>(dz*d), Sf, Vo, Vf, ppar.Ng);
	CudaCheckError();
}
#endif

void	updateMThetaGpu(void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
	const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock,
		     cudaStream_t &stream, const bool wMod)
{
	if (Vo>Vf)
		return ;

	updateMThGpu(m, v, m2, ppar, dz, c, d, Vo, Vf, precision, xBlock, yBlock, zBlock, stream);
	return;
}



void	updateVThetaGpu(const void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
	const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock,
		     cudaStream_t &stream, const bool wMod)
{
	if (Vo>Vf)
		return ;

	switch (wMod) {

		case	true:
			updateVThModGpu(m, v, m2, ppar, dz, c, d, Vo, Vf, precision, xBlock, yBlock, zBlock, stream);
			break;

		case	false:
			updateVThNmdGpu(m, v, m2, ppar, dz, c, d, Vo, Vf, precision, xBlock, yBlock, zBlock, stream);
			break;
	}

	return;
}

void	propThetaGpu(const void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
	const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock,
		     cudaStream_t &stream, const bool wMod)
{
	if (Vo>Vf)
		return ;

	static int cachedModAtan = -1;
	if (wMod && cachedModAtan != static_cast<int>(modAtan)) {
		cudaMemcpyToSymbol(modAtanGpu, &modAtan, sizeof(bool));
		cachedModAtan = static_cast<int>(modAtan);
	}

	switch (wMod) {

		case	true:
			propThModGpu(m, v, m2, ppar, dz, c, d, Vo, Vf, precision, xBlock, yBlock, zBlock, stream);
			break;

		case	false:
			propThNmdGpu(m, v, m2, ppar, dz, c, d, Vo, Vf, precision, xBlock, yBlock, zBlock, stream);
			break;
	}

	return;
}
