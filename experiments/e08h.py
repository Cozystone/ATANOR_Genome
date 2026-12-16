from .e08e import run
from atcu.motor_basis import MotorBasis

if __name__=="__main__":
    import sys
    run(int(sys.argv[1]),MotorBasis,"e08h",warm=True,trace=True)
