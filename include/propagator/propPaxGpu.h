#ifndef	_PROP_PAX_GPU_
	#define	_PROP_PAX_GPU_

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
);

#ifdef USE_GRAV
void rotatePaxionGravityGpu(
    void *m, void *v, const void *grav, PropParms ppar, double dt,
    size_t Vo, size_t Vf, FieldPrecision precision,
    size_t xBlock, size_t yBlock, size_t zBlock, cudaStream_t stream);
void updatePaxionGravityMomentumGpu(
    const void *grav, void *gravP, PropParms ppar, double dz, double c,
    size_t Vo, size_t Vf, FieldPrecision precision,
    size_t xBlock, size_t yBlock, size_t zBlock, cudaStream_t stream);
void updatePaxionGravityFieldGpu(
    void *grav, const void *gravP, PropParms ppar, double dz, double d,
    size_t Vo, size_t Vf, FieldPrecision precision,
    size_t xBlock, size_t yBlock, size_t zBlock, cudaStream_t stream);
#endif
#endif
