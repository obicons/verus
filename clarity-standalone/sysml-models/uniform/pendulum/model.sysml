package RotaryInvertedPendulum {
    private import ScalarValues::*;
    private import ISQ::*;
    private import SI::*;
    private import Quantities::*;
    private import MeasurementReferences::*;

    // CLARITY annotations used by the three standalone reference models.
    metadata def Neural;
    metadata def NeuralRequirement;
    metadata def Prohibition;
    metadata def Obligation;
    metadata def Termination;
    metadata def ScenarioInput;
    metadata def ScenarioConstraint;
    metadata def Completion;
    metadata def ContinuousHold;
    metadata def ContinuousRate;
    metadata def AnalyticFunction;

    /*
     * SOURCE PROVENANCE -- comments only; no executable semantics
     *
     * Primary and controlling process definition:
     * T. Rasanen and V.-P. Pyrhonen, "State feedback control of a rotary
     * inverted pendulum," Finnish Society of Automation, 2019.
     * https://www.automaatioseura.fi/site/assets/files/2398/procap2352_rasanenpyrhonen.pdf
     * Supports: QUBE-Servo 2 experiment identity; state convention; rounded
     * equation-24 A/B coefficients; equation-27 velocity estimator; equation-
     * 32 LQR gain; 1 ms measurements; balance envelope; centered experiment.
     * (This model replaces the paper's equation-27 velocity estimator with
     * rate sensors: every state is read by a sensor; see the sensor part.)
     * This paper is authoritative when other QUBE examples differ.
     *
     * Complementary same-platform manufacturer facts only:
     * Quanser, "QUBE-Servo 2 Product Information Sheet v1.0"
     * https://www.quanser.com/wp-content/uploads/2017/03/QUBE_Servo_2_Product_Info_Sheet_v1.0.pdf
     * Quanser, "QUBE-Servo 2 User Manual," v1.0 (archived copy)
     * https://manuals.plus/m/ec3a4b23ac24cda93b3b79da157bec38b85cd363bd2365b4ebc718ad27be92a5
     * Quanser QUARC QUBE-Servo 2 device documentation
     * https://docs.quanser.com/quarc/documentation/qube_servo2_usb.html
     * Supports: hardware identity/interface and amplifier limits. These
     * references do not replace the paper's plant matrix or controller.
     *
     * Project-defined, not source equations: the plant observed every
     * stepDurationSeconds with the voltage held over each interval (the paper
     * reports 1 ms measurements), the rate sensors (stand-ins), task completion tolerances,
     * the local-envelope learned-controller safety contract (LQR retained only
     * as a comparison controller), and the chosen action-execution ordering.
     * The model is balance-phase
     * only and does not model swing-up, thermal/current dynamics, sensor
     * errors beyond each sensor's stated precision, or arbitrary hardware
     * variation.
     */

    // This model is the balance-phase abstraction of the particular
    // QUBE-Servo 2 experiment documented by Rasanen and Pyrhonen (2019).
    // It deliberately does not claim to model swing-up or every QUBE revision.
    // Physical state, sensor state, proposed voltage, and executed
    // voltage are distinct symbols.


    // holdMin(x) and holdMax(x): the lowest and highest value of the stepped
    // state x over the whole hold that the decision's command starts. A
    // #NeuralRequirement bounds them; the extraction gives each a hold envelope.
    calc def holdMin {
        in x : ScalarQuantityValue;
        return value : ScalarQuantityValue;
    }

    calc def holdMax {
        in x : ScalarQuantityValue;
        return value : ScalarQuantityValue;
    }

    #AnalyticFunction calc def quantize {
        doc /* Sensor reading: x rounded to the nearest multiple of step,
         * step*floor(x/step + 0.5). Primitive binding: simulation uses that
         * expression in binary64. The linear extraction reads quantize(x, step)
         * as x with a reading error of at most step/2. */
        in x : Real;
        in step : Real;
        return value : Real;
    }

    item def PendulumPhysicalState {
        attribute armAngleRadians : AngularMeasureValue;
        attribute pendulumAngleFromUprightRadians : AngularMeasureValue;
        attribute armAngularVelocityRadiansPerSecond : AngularVelocityValue;
        attribute pendulumAngularVelocityRadiansPerSecond : AngularVelocityValue;
    }

    port def PendulumPhysicalStatePort {
        in item physical : PendulumPhysicalState;
    }

    item def PendulumReading {
        attribute armAngleRadians : AngularMeasureValue;
        attribute pendulumAngleFromUprightRadians : AngularMeasureValue;
        attribute armAngularVelocityRadiansPerSecond : AngularVelocityValue;
        attribute pendulumAngularVelocityRadiansPerSecond : AngularVelocityValue;
    }

    port def PendulumSensorPort {
        in item reading : PendulumReading;
    }

    item def MotorVoltageCommand {
        attribute volts : ElectricPotentialDifferenceValue;
    }

    port def MotorVoltageCommandPort {
        in item command : MotorVoltageCommand;
    }

    item def StateDerivative {
        attribute armAngleRate : AngularVelocityValue;
        attribute pendulumAngleRate : AngularVelocityValue;
        attribute armAngularAcceleration : AngularAccelerationValue;
        attribute pendulumAngularAcceleration : AngularAccelerationValue;
    }

    part def RotaryPendulumPlant {
        // Physical state. Pendulum angle is zero at the upright equilibrium.
        attribute armAngleRadians : AngularMeasureValue;
        attribute pendulumAngleFromUprightRadians : AngularMeasureValue;
        attribute armAngularVelocityRadiansPerSecond : AngularVelocityValue;
        attribute pendulumAngularVelocityRadiansPerSecond : AngularVelocityValue;

        // Linearized QUBE-Servo 2 state-space coefficients about upright.
        // State order: arm angle, pendulum angle, arm rate, pendulum rate.
        attribute armAccelerationFromPendulum : ScalarQuantityValue;
        attribute armAccelerationFromArmRate : ScalarQuantityValue;
        attribute armAccelerationFromPendulumRate : ScalarQuantityValue;
        attribute armAccelerationFromVoltage : ScalarQuantityValue;
        attribute pendulumAccelerationFromPendulum : ScalarQuantityValue;
        attribute pendulumAccelerationFromArmRate : ScalarQuantityValue;
        attribute pendulumAccelerationFromPendulumRate : ScalarQuantityValue;
        attribute pendulumAccelerationFromVoltage : ScalarQuantityValue;
        attribute stepDurationSeconds : DurationValue;

        port motorVoltagePort : MotorVoltageCommandPort;
        port physicalStatePort : ~PendulumPhysicalStatePort;

        action step {
            in dt : Real;

            item derivative : StateDerivative;
            assign derivative.armAngleRate := armAngularVelocityRadiansPerSecond;
            assign derivative.pendulumAngleRate := pendulumAngularVelocityRadiansPerSecond;
            assign derivative.armAngularAcceleration :=
                armAccelerationFromPendulum * pendulumAngleFromUprightRadians +
                armAccelerationFromArmRate * armAngularVelocityRadiansPerSecond +
                armAccelerationFromPendulumRate * pendulumAngularVelocityRadiansPerSecond +
                armAccelerationFromVoltage * motorVoltagePort.command.volts;
            assign derivative.pendulumAngularAcceleration :=
                pendulumAccelerationFromPendulum * pendulumAngleFromUprightRadians +
                pendulumAccelerationFromArmRate * armAngularVelocityRadiansPerSecond +
                pendulumAccelerationFromPendulumRate * pendulumAngularVelocityRadiansPerSecond +
                pendulumAccelerationFromVoltage * motorVoltagePort.command.volts;

            // Continuous plant: each #ContinuousHold assignment gives its
            // state's time derivative, with the executed voltage held over
            // the step. The four states advance together by the exact
            // solution of this linear ODE, not by an integration rule.
            #ContinuousHold assign armAngleRadians := derivative.armAngleRate;
            #ContinuousHold assign pendulumAngleFromUprightRadians :=
                derivative.pendulumAngleRate;
            #ContinuousHold assign armAngularVelocityRadiansPerSecond :=
                derivative.armAngularAcceleration;
            #ContinuousHold assign pendulumAngularVelocityRadiansPerSecond :=
                derivative.pendulumAngularAcceleration;
        }

        bind physicalStatePort.physical.armAngleRadians = armAngleRadians;
        bind physicalStatePort.physical.pendulumAngleFromUprightRadians =
            pendulumAngleFromUprightRadians;
        bind physicalStatePort.physical.armAngularVelocityRadiansPerSecond =
            armAngularVelocityRadiansPerSecond;
        bind physicalStatePort.physical.pendulumAngularVelocityRadiansPerSecond =
            pendulumAngularVelocityRadiansPerSecond;
    }

    part def PendulumSensors {
        // Every state is read by its own sensor. Values are intentionally
        // distinct from physical values.
        attribute armAngleRadians : AngularMeasureValue;
        attribute pendulumAngleFromUprightRadians : AngularMeasureValue;
        attribute armAngularVelocityRadiansPerSecond : AngularVelocityValue;
        attribute pendulumAngularVelocityRadiansPerSecond : AngularVelocityValue;
        // Angle resolution of both optical encoders: one count.
        attribute angleResolutionRadians : AngularMeasureValue;
        // Precision (largest reading error) of each rate sensor.
        attribute armRatePrecisionRadiansPerSecond : AngularVelocityValue;
        attribute pendulumRatePrecisionRadiansPerSecond : AngularVelocityValue;

        port plantPort : PendulumPhysicalStatePort;
        port upstreamPort : ~PendulumSensorPort;

        action step {
            in dt : Real;

            // The encoders report whole counts: each angle quantized to the
            // encoder resolution.
            assign armAngleRadians :=
                quantize(plantPort.physical.armAngleRadians, angleResolutionRadians);
            assign pendulumAngleFromUprightRadians :=
                quantize(plantPort.physical.pendulumAngleFromUprightRadians, angleResolutionRadians);
            // The rate sensors report each rate to within its precision: quantized
            // to twice the precision, so the reading error is at most the
            // precision.
            assign armAngularVelocityRadiansPerSecond :=
                quantize(plantPort.physical.armAngularVelocityRadiansPerSecond,
                         2.0 * armRatePrecisionRadiansPerSecond);
            assign pendulumAngularVelocityRadiansPerSecond :=
                quantize(plantPort.physical.pendulumAngularVelocityRadiansPerSecond,
                         2.0 * pendulumRatePrecisionRadiansPerSecond);

            item reading : PendulumReading;
            assign reading.armAngleRadians := armAngleRadians;
            assign reading.pendulumAngleFromUprightRadians :=
                pendulumAngleFromUprightRadians;
            assign reading.armAngularVelocityRadiansPerSecond :=
                armAngularVelocityRadiansPerSecond;
            assign reading.pendulumAngularVelocityRadiansPerSecond :=
                pendulumAngularVelocityRadiansPerSecond;
            send reading via upstreamPort;
        }
    }

    part def MotorAmplifier {
        attribute maximumVoltageMagnitude : ElectricPotentialDifferenceValue;
        attribute proposedVoltage : ElectricPotentialDifferenceValue;
        attribute executedVoltage : ElectricPotentialDifferenceValue;

        port proposalPort : MotorVoltageCommandPort;
        port drivePort : ~MotorVoltageCommandPort;

        // The command transition mirrors the item-triggered actuator pattern
        // used by the three standalone CLARITY reference models. The held
        // executed voltage is applied by the plant during the next step.

        exhibit state amplifierBehavior {
            entry; then waiting;
            state waiting;

            transition above_motor_limit
                first waiting
                accept proposal : MotorVoltageCommand via proposalPort
                if proposal.volts > maximumVoltageMagnitude
                do action {
                    assign proposedVoltage := proposal.volts;
                    assign executedVoltage := maximumVoltageMagnitude;
                }
                then waiting;

            transition below_motor_limit
                first waiting
                accept proposal : MotorVoltageCommand via proposalPort
                if proposal.volts < -maximumVoltageMagnitude
                do action {
                    assign proposedVoltage := proposal.volts;
                    assign executedVoltage := -maximumVoltageMagnitude;
                }
                then waiting;

            transition inside_motor_limit
                first waiting
                accept proposal : MotorVoltageCommand via proposalPort
                if proposal.volts <= maximumVoltageMagnitude and
                   proposal.volts >= -maximumVoltageMagnitude
                do action {
                    assign proposedVoltage := proposal.volts;
                    assign executedVoltage := proposal.volts;
                }
                then waiting;
        }

        bind drivePort.command.volts = executedVoltage;
    }

    part def BalanceController {
        // Parts the controller's #NeuralRequirement names.
        ref part amplifier : MotorAmplifier;
        ref part plant : RotaryPendulumPlant;

        attribute targetArmAngleRadians : AngularMeasureValue;
        // Task horizon (project experiment setting) and completion dwell:
        // the balance task completes at one point, so no hold is required.
        attribute episodeDeadlineSeconds : DurationValue;
        attribute requiredHoldSeconds : DurationValue;
        attribute captureAngleRadians : AngularMeasureValue;
        attribute completionArmAngleToleranceRadians : AngularMeasureValue;
        attribute completionPendulumAngleToleranceRadians : AngularMeasureValue;
        attribute completionAngularVelocityToleranceRadiansPerSecond : AngularVelocityValue;
        attribute armAngleGain : ScalarQuantityValue;
        attribute pendulumAngleGain : ScalarQuantityValue;
        attribute armAngularVelocityGain : ScalarQuantityValue;
        attribute pendulumAngularVelocityGain : ScalarQuantityValue;

        attribute lastProposedVoltage : ElectricPotentialDifferenceValue;
        // Snapshot of the exact observation used to compute
        // lastProposedVoltage.  These are controller-owned history, distinct
        // from the encoder's current reading.
        attribute lastObservedArmAngleRadians : AngularMeasureValue;
        attribute lastObservedPendulumAngleFromUprightRadians : AngularMeasureValue;
        attribute lastObservedArmAngularVelocityRadiansPerSecond : AngularVelocityValue;
        attribute lastObservedPendulumAngularVelocityRadiansPerSecond : AngularVelocityValue;

        port sensorPort : PendulumSensorPort;
        port proposalPort : ~MotorVoltageCommandPort;

        #Neural action def Policy {
            in armAngleRadians : AngularMeasureValue;
            in pendulumAngleFromUprightRadians : AngularMeasureValue;
            in armAngularVelocityRadiansPerSecond : AngularVelocityValue;
            in pendulumAngularVelocityRadiansPerSecond : AngularVelocityValue;
            in targetArmAngleRadians : AngularMeasureValue;
            in #Completion done : Boolean;

            out proposedMotorVoltage : ElectricPotentialDifferenceValue;
        }

        #NeuralRequirement requirement 'Shield Admits Voltage' {
            subject p : Policy;
            // What the shield guarantees: the voltage is within the amplifier
            // range, and the pendulum stays within the capture envelope over
            // the whole hold this voltage starts.
            require constraint {
                p.proposedMotorVoltage >= -amplifier.maximumVoltageMagnitude and
                p.proposedMotorVoltage <= amplifier.maximumVoltageMagnitude and
                holdMin(plant.pendulumAngleFromUprightRadians) >= -captureAngleRadians and
                holdMax(plant.pendulumAngleFromUprightRadians) <= captureAngleRadians
            }
        }

        action step {
            in dt : Real;

            item reading : PendulumReading;
            accept reading : PendulumReading via sensorPort.reading;

            action policyCall : Policy {
                in armAngleRadians := reading.armAngleRadians;
                in pendulumAngleFromUprightRadians :=
                    reading.pendulumAngleFromUprightRadians;
                in armAngularVelocityRadiansPerSecond :=
                    reading.armAngularVelocityRadiansPerSecond;
                in pendulumAngularVelocityRadiansPerSecond :=
                    reading.pendulumAngularVelocityRadiansPerSecond;
                in targetArmAngleRadians := targetArmAngleRadians;
                in done :=
                    reading.armAngleRadians >=
                        targetArmAngleRadians - completionArmAngleToleranceRadians and
                    reading.armAngleRadians <=
                        targetArmAngleRadians + completionArmAngleToleranceRadians and
                    reading.pendulumAngleFromUprightRadians >=
                        -completionPendulumAngleToleranceRadians and
                    reading.pendulumAngleFromUprightRadians <=
                        completionPendulumAngleToleranceRadians and
                    reading.armAngularVelocityRadiansPerSecond >=
                        -completionAngularVelocityToleranceRadiansPerSecond and
                    reading.armAngularVelocityRadiansPerSecond <=
                        completionAngularVelocityToleranceRadiansPerSecond and
                    reading.pendulumAngularVelocityRadiansPerSecond >=
                        -completionAngularVelocityToleranceRadiansPerSecond and
                    reading.pendulumAngularVelocityRadiansPerSecond <=
                        completionAngularVelocityToleranceRadiansPerSecond;
            }

            assign lastObservedArmAngleRadians := reading.armAngleRadians;
            assign lastObservedPendulumAngleFromUprightRadians :=
                reading.pendulumAngleFromUprightRadians;
            assign lastObservedArmAngularVelocityRadiansPerSecond :=
                reading.armAngularVelocityRadiansPerSecond;
            assign lastObservedPendulumAngularVelocityRadiansPerSecond :=
                reading.pendulumAngularVelocityRadiansPerSecond;
            assign lastProposedVoltage := policyCall.proposedMotorVoltage;
            item command : MotorVoltageCommand;
            assign command.volts := policyCall.proposedMotorVoltage;
            send command via proposalPort;
        }
    }

    part def RotaryInvertedPendulumSystem {
        part plant : RotaryPendulumPlant;
        part sensors : PendulumSensors;
        part amplifier : MotorAmplifier;
        part controller : BalanceController;

        flow from plant.physicalStatePort to sensors.plantPort;
        connect sensors.upstreamPort to controller.sensorPort;
        bind controller.amplifier = amplifier;
        bind controller.plant = plant;
        connect controller.proposalPort to amplifier.proposalPort;
        flow from amplifier.drivePort to plant.motorVoltagePort;

        attribute currentTimeSeconds : DurationValue = 0.0 [s];
        attribute stepDurationSeconds : DurationValue = 0.01 [s];

        action step {
            in dt : Real;
            #ContinuousRate assign currentTimeSeconds :=
                currentTimeSeconds + stepDurationSeconds;
        }

        #Prohibition
        requirement def 'Motor Voltage Within Authorized Range' {
            doc /* The voltage actually executed by the amplifier shall remain within its configured range. */
            subject s : RotaryInvertedPendulumSystem;
            require constraint {
                s.amplifier.executedVoltage >=
                    -s.amplifier.maximumVoltageMagnitude and
                s.amplifier.executedVoltage <=
                    s.amplifier.maximumVoltageMagnitude
            }
        }

        #Prohibition
        requirement def 'Stay Within Balance Controller Envelope' {
            doc /* During balance operation, the physical pendulum shall remain within the source experiment's configured upright envelope. */
            subject s : RotaryInvertedPendulumSystem;
            require constraint {
                s.plant.pendulumAngleFromUprightRadians >=
                        -s.controller.captureAngleRadians and
                s.plant.pendulumAngleFromUprightRadians <=
                        s.controller.captureAngleRadians
            }
        }

        #Obligation
        requirement def 'Controller Delivers Selected Voltage' {
            subject s : RotaryInvertedPendulumSystem;
            require constraint {
                s.currentTimeSeconds > 0.0 implies
                    s.amplifier.executedVoltage == s.controller.lastProposedVoltage
            }
        }

    }

    part system : RotaryInvertedPendulumSystem {
        part :>> plant {
            // Episode start (#ScenarioInput): drawn from the start groups in
            // startConstraints below. The default is the source
            // experiment's balance trial start, upright rest.
            #ScenarioInput attribute :>> armAngleRadians = 0.0 [rad];
            #ScenarioInput attribute :>> pendulumAngleFromUprightRadians = 0.0 [rad];
            #ScenarioInput attribute :>> armAngularVelocityRadiansPerSecond = 0.0 [rad/s];
            #ScenarioInput attribute :>> pendulumAngularVelocityRadiansPerSecond = 0.0 [rad/s];

            attribute :>> armAccelerationFromPendulum = -41.6 [s^-2];
            attribute :>> armAccelerationFromArmRate = -4.16 [s^-1];
            attribute :>> armAccelerationFromPendulumRate = 1.37 [s^-1];
            attribute :>> armAccelerationFromVoltage = 13.9 [rad/(s^2*V)];
            attribute :>> pendulumAccelerationFromPendulum = 72.4 [s^-2];
            attribute :>> pendulumAccelerationFromArmRate = -4.11 [s^-1];
            attribute :>> pendulumAccelerationFromPendulumRate = -2.40 [s^-1];
            attribute :>> pendulumAccelerationFromVoltage = 13.7 [rad/(s^2*V)];
            attribute :>> stepDurationSeconds = 0.01 [s];
        }

        part :>> sensors {
            // At the episode start the sensors read the true start state
            // (startConstraints).
            #ScenarioInput attribute :>> armAngleRadians = 0.0 [rad];
            #ScenarioInput attribute :>> pendulumAngleFromUprightRadians = 0.0 [rad];
            #ScenarioInput attribute :>> armAngularVelocityRadiansPerSecond = 0.0 [rad/s];
            #ScenarioInput attribute :>> pendulumAngularVelocityRadiansPerSecond = 0.0 [rad/s];
            // Quanser QUBE-Servo 2: 512-line encoders read in 4X quadrature
            // (product sheet "512 counts/revolution, non-quadrature"; QUARC
            // driver "4X quadrature mode" only) = 2048 counts/rev, so 2*pi/2048.
            attribute :>> angleResolutionRadians = 0.0030679615757712823 [rad];
            // Rate sensors. The QUBE-Servo 2 references state no rate
            // accuracy (its motor tachometer is software-based, counts/s, no
            // accuracy) and have no pendulum rate sensor, so both are a
            // stand-in: a HEIDENHAIN ECN 425 absolute shaft encoder per joint
            // (Rotary Encoders catalog 2016, p. 35: 33 554 432 positions per
            // revolution (25 bits), system accuracy +-20 arc seconds), whose
            // speed reading is the position change over one 0.01 s step.
            // Precision = (2 * 20 arcsec + 1 position) / 0.01 s
            // = 0.0194113 rad/s at any speed, rounded up.
            attribute :>> armRatePrecisionRadiansPerSecond = 0.01942 [rad/s];
            attribute :>> pendulumRatePrecisionRadiansPerSecond = 0.01942 [rad/s];
        }

        part :>> amplifier {
            attribute :>> maximumVoltageMagnitude = 10.0 [V];
            attribute :>> proposedVoltage = 0.0 [V];
            attribute :>> executedVoltage = 0.0 [V];
        }

        part :>> controller {
            #ScenarioInput attribute :>> targetArmAngleRadians = 0.0 [rad];
            attribute :>> episodeDeadlineSeconds = 10.0 [s];
            attribute :>> requiredHoldSeconds = 0.0 [s];
            attribute :>> captureAngleRadians = 0.349065850399 [rad];
            attribute :>> completionArmAngleToleranceRadians = 0.017453292520 [rad];
            attribute :>> completionPendulumAngleToleranceRadians = 0.017453292520 [rad];
            attribute :>> completionAngularVelocityToleranceRadiansPerSecond = 0.05 [rad/s];
            attribute :>> armAngleGain = -3.8730 [V/rad];
            attribute :>> pendulumAngleGain = 51.2299 [V/rad];
            attribute :>> armAngularVelocityGain = -2.2650 [V*s/rad];
            attribute :>> pendulumAngularVelocityGain = 4.3458 [V*s/rad];
            attribute :>> lastProposedVoltage = 0.0 [V];
            attribute :>> lastObservedArmAngleRadians = 0.0 [rad];
            attribute :>> lastObservedPendulumAngleFromUprightRadians = 0.0 [rad];
            attribute :>> lastObservedArmAngularVelocityRadiansPerSecond = 0.0 [rad/s];
            attribute :>> lastObservedPendulumAngularVelocityRadiansPerSecond = 0.0 [rad/s];
        }

        // Randomized episode start: one of four start groups, chosen with
        // equal chance, then each value drawn uniformly from its range.
        //   rest: upright and still (the source balance trial start);
        //   displaced arm: arm within 30 degrees, pendulum upright, still;
        //   tilted pendulum: pendulum 1.5 to 5 degrees either side, still;
        //   moving: arm within 15 degrees, pendulum within 3 degrees, arm
        //   rate within 0.75 rad/s, pendulum rate within 0.5 rad/s.
        // The sensors start reading the true start state.
        #ScenarioConstraint constraint startConstraints {
            ((plant.armAngleRadians == 0.0 and
              plant.pendulumAngleFromUprightRadians == 0.0 and
              plant.armAngularVelocityRadiansPerSecond == 0.0 and
              plant.pendulumAngularVelocityRadiansPerSecond == 0.0) or
             (plant.armAngleRadians >= -0.523598775598 and
              plant.armAngleRadians <= 0.523598775598 and
              plant.pendulumAngleFromUprightRadians == 0.0 and
              plant.armAngularVelocityRadiansPerSecond == 0.0 and
              plant.pendulumAngularVelocityRadiansPerSecond == 0.0) or
             (plant.armAngleRadians == 0.0 and
              ((plant.pendulumAngleFromUprightRadians >= 0.026179938780 and
                plant.pendulumAngleFromUprightRadians <= 0.087266462600) or
               (plant.pendulumAngleFromUprightRadians >= -0.087266462600 and
                plant.pendulumAngleFromUprightRadians <= -0.026179938780)) and
              plant.armAngularVelocityRadiansPerSecond == 0.0 and
              plant.pendulumAngularVelocityRadiansPerSecond == 0.0) or
             (plant.armAngleRadians >= -0.261799387799 and
              plant.armAngleRadians <= 0.261799387799 and
              plant.pendulumAngleFromUprightRadians >= -0.052359877560 and
              plant.pendulumAngleFromUprightRadians <= 0.052359877560 and
              plant.armAngularVelocityRadiansPerSecond >= -0.75 and
              plant.armAngularVelocityRadiansPerSecond <= 0.75 and
              plant.pendulumAngularVelocityRadiansPerSecond >= -0.5 and
              plant.pendulumAngularVelocityRadiansPerSecond <= 0.5)) and
            sensors.armAngleRadians == plant.armAngleRadians and
            sensors.pendulumAngleFromUprightRadians == plant.pendulumAngleFromUprightRadians and
            sensors.armAngularVelocityRadiansPerSecond == plant.armAngularVelocityRadiansPerSecond and
            sensors.pendulumAngularVelocityRadiansPerSecond == plant.pendulumAngularVelocityRadiansPerSecond
        }

        #ScenarioConstraint constraint scenarioConstraints {
            controller.targetArmAngleRadians >= -1.570796326795 and
            controller.targetArmAngleRadians <= 1.570796326795 and
            plant.stepDurationSeconds == stepDurationSeconds
        }
    }
}
