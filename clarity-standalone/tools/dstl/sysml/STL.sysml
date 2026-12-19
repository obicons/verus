library package STL {
    doc /*
     * Bounded-time signal temporal logic operators for SysML v2 requirements.
     * A requirement uses them inside its constraint, e.g.
     *   T > alarm implies STL::eventually(0.0, 90.0, { T <= alarm })
     * The bounds are seconds from the time the call is evaluated (both ends
     * included); each condition is a Boolean constraint evaluated over the
     * window. The requirement kind (#Prohibition, #Obligation) supplies the
     * outer "at every time of the run". until(lower, upper, hold, goal) holds
     * when goal holds at some time in [lower, upper] and hold holds from the
     * start up to and including that time.
     * CLARITY's parser (sysml-models/sysml_parser.py, TEMPORAL_OPERATORS)
     * reads exactly these calls; tools/dstl/tests/test_stl_library.py checks
     * the two agree.
     */
    private import ScalarValues::*;

    calc def always {
        in lowerSeconds : Real;
        in upperSeconds : Real;
        in constraint condition;
        return : Boolean;
    }

    calc def eventually {
        in lowerSeconds : Real;
        in upperSeconds : Real;
        in constraint condition;
        return : Boolean;
    }

    calc def 'until' {
        in lowerSeconds : Real;
        in upperSeconds : Real;
        in constraint hold;
        in constraint goal;
        return : Boolean;
    }
}
