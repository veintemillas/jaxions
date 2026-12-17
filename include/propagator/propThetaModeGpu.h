#ifndef PROP_THETA_MODE_GPU_H
#define PROP_THETA_MODE_GPU_H

#include "scalar/scalarField.h"

#ifdef USE_GPU

/* Relativistic radial-mode evolution on the GPU.  The mode arrays are always
 * double precision, independently of the precision of a later 3D field. */
void propagateThetaModesGpu(Scalar *field, void *psi, void *psiNext,
                            PropParms ppar, double dt,
                            double kickCoefficient,
                            double driftCoefficient);

/* The hilltop-safe epsilon background is evolved on the host.  After the
 * stage time changes, this writes its equivalent Psi/Psi' pair into the
 * device mode arrays without downloading the other modes. */
void setThetaModeBackgroundGpu(void *psi, void *psiPrime,
                               double value, double derivative);

#endif

#endif
