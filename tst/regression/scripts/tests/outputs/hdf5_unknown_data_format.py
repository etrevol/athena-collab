# Regression test for an HDF5 output block whose data_format HDF5 cannot use
#
# Runs the Sod shock tube with its tabular output switched to HDF5 on the command line,
# so the block keeps the printf-style data_format of a table. The block must fall back
# to the default HDF5 precision and write its file; before the fix it was left out of
# the output list as a null node, and the run crashed.

# Modules
import logging
import numpy as np
import sys
import scripts.utils.athena as athena
sys.path.insert(0, '../../vis/python')
import athena_read  # noqa
athena_read.check_nan_flag = True
logger = logging.getLogger('athena' + __name__[7:])  # set logger name based on module


# Prepare Athena++
def prepare(**kwargs):
    logger.debug('Running test ' + __name__)
    athena.configure('hdf5', prob='shock_tube', **kwargs)
    athena.make()


# Run Athena++
def run(**kwargs):
    arguments = ['output1/file_type=hdf5', 'time/tlim=0.02']
    athena.run('hydro/athinput.sod', arguments)


# Analyze outputs
def analyze():
    data = athena_read.athdf('bin/Sod.out1.00002.athdf', dtype=np.float64)
    rho = data['rho']
    if not np.all(np.isfinite(rho)):
        logger.warning('Non-finite density in the HDF5 output')
        return False
    if abs(np.max(rho) - 1.0) > 1e-6 or abs(np.min(rho) - 0.125) > 1e-6:
        logger.warning('Density outside the initial Sod states: %g to %g',
                       np.min(rho), np.max(rho))
        return False
    return True
