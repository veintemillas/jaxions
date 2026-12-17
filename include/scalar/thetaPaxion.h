#ifndef	_THETA_PAXION_
	#define	_THETA_PAXION_

	#include "scalar/scalarField.h"

	/* Representation-independent public entry point. */
	void	axionToPaxion	(Scalar *field );
	/* Backwards-compatible name used by older programs. */
	void	thetaToPaxion	(Scalar *field );
#endif
