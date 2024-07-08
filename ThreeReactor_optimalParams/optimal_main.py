import  reactor_stable_fit as fit
def main():
    kp21 = 3.2e5
    kp22 = 7.0e5
    kp23 = 8.5e5
    kp24 = 3.5e5

    ktr21 = 1.2E+04
    ktr22 = 7.5E+03
    ktr23 = 3.6E+03
    ktr24 = 8.5E+02
    ktM21 = 1.0e3
    ktM22 = 7.5e2
    ktM23 = 3e2
    ktM24 = 3e1

    kd2 = 0.65
    x=[kp21, kp22, kp23, kp24, ktr21, ktr22, ktr23, ktr24, ktM21, ktM22, ktM23, ktM24, kd2]
    fit.AllReactor().stable_fitness(x)


if __name__ == '__main__':
    main()