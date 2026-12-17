#ifndef	_PROP_THETA_GPU_
	#define	_PROP_THETA_GPU_
	
	void	updateMThetaGpu	(void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
		const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock,
				 cudaStream_t &stream, const bool wMod);
	void	updateVThetaGpu	(const void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
		const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock,
				 cudaStream_t &stream, const bool wMod);

#ifdef USE_GRAV
	void	updateVThetaGravityGpu(const void * __restrict__ m, void * __restrict__ v,
		void * __restrict__ grav, void * __restrict__ grav_p, PropParms ppar,
		const double dz, const double c, const uint Vo, const uint Vf,
		FieldPrecision precision, cudaStream_t &stream, const bool wMod);
	void	updateVThetaAngularGravityGpu(const void * __restrict__ m, void * __restrict__ v,
		void * __restrict__ grav, void * __restrict__ grav_p, PropParms ppar,
		const double dz, const double c, const uint Vo, const uint Vf,
		FieldPrecision precision, cudaStream_t &stream, const bool wMod, const int thetaShift);
	void	updateMThetaGravityGpu(void * __restrict__ m, void * __restrict__ v,
		void * __restrict__ grav, void * __restrict__ grav_p, PropParms ppar,
		const double dz, const double d, const uint Vo, const uint Vf,
		FieldPrecision precision, cudaStream_t &stream);
#endif

	void	propThetaGpu	(const void * __restrict__ m, void * __restrict__ v, void * __restrict__ m2, PropParms ppar, const double dz, const double c, const double d,
		const uint Vo, const uint Vf, FieldPrecision precision, const int xBlock, const int yBlock, const int zBlock,
				 cudaStream_t &stream, const bool wMod);
#endif
