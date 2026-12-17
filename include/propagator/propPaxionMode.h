#ifndef _PROP_PAXION_MODE_
#define _PROP_PAXION_MODE_

#include "scalar/scalarField.h"

/* Relativistic radial Psi/Psi' -> non-relativistic Upsilon conversion. */
void thetaModesToPaxion(Scalar *field);

/* Reference implementation of the forced, linearized paxion mode equation. */
void propagatePaxionModesCpu(Scalar *field, double dt);

#ifdef USE_GPU
/* GPU implementation; mode data reside in the Scalar mode device buffers. */
void propagatePaxionModesGpu(Scalar *field, double dt);
#endif

#endif
