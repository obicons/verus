package FischertechnikHighBayWarehouse {
    private import ScalarValues::*;
    private import ISQ::*;
    private import SI::*;
    private import Quantities::*;
    private import MeasurementReferences::*;
    private import STL::*;

    // CLARITY annotations used by the standalone reference models.
    metadata def Neural;
    metadata def NeuralRequirement;
    metadata def Prohibition;
    metadata def Obligation;
    metadata def ScenarioInput;
    metadata def ScenarioConstraint;
    metadata def Completion;
    metadata def ContinuousHold;
    metadata def ContinuousRate;
    metadata def AnalyticFunction;

    /*
     * SOURCE PROVENANCE -- comments only; no executable semantics
     *
     * HBW -- fischertechnik, Automated High-Bay Warehouse 24V, art. no.
     * 536631 (13 pp.): terminal table (I1 reference switch horizontal
     * axis; B1/B2 encoder horizontal axis; Q3 motor horizontal towards
     * rack, Q4 towards conveyor belt), "Technical data" (encoder motor:
     * 24 V, 2.03 W at 214 rpm, 320 mA at maximum power, gearbox 25:1,
     * 3 pulses per motor revolution = 75 per output revolution, two
     * phase-shifted pulses), Table 1 (calibrated positions in encoder
     * pulses: conveyor belt X_0 = 10, rows X_1 = 760, X_2 = 1365,
     * X_3 = 1972; levels Y_1 = 85, Y_2 = 460, Y_3 = 850, belt Y_0 = 729).
     *
     * ENCODER MOTOR -- fischertechnik datasheet, Encoder motor 24V, art. no.
     * 144643 (FT-T-KN, 2017-04-11): T-N-I characteristic at 24 V on the
     * output shaft, no-load speed 440 rpm, stall torque 1800 g*cm,
     * stall current 0.60 A, maximum output 2.030 W at half stall torque;
     * quadrature encoder, push-pull output, 1 kHz maximum.
     *
     * FACTORY -- fischertechnik, Learning Factory 4.0 24V, S7-1500
     * documentation (EN, 2022-07-29): HBW assignment plan (Q3/Q4 at
     * %Q1.2/%Q1.3, PWM horizontal M2 at %QW9; encoder B1/B2 at %I5.1/%I5.5,
     * read by the counter module); "Pulse width modulation": a
     * bidirectional motor is switched by a relay for its direction and
     * supplied through its PWM terminal. The FACTORY "Components" page
     * gives different encoder-motor data (0.9 W, 200 rpm, 20.4:1, 61.2
     * pulses per revolution), a different motor version; this model uses
     * the HBW and ENCODER MOTOR sheets, which agree with each other.
     *
     * Scope. The arm of the HBW is its stacker crane (rack feeder): a
     * horizontal axis and a vertical axis, each driven by an encoder motor
     * through a worm spindle, and a cantilever driven by an S motor between
     * two end switches (I5, I6). The continuous models have one real
     * control input, so this model is the horizontal axis: the carriage's
     * travel between the conveyor belt and the far row of the rack. The
     * vertical axis has the same motor and the same form (its positions
     * are Table 1's Y values); the cantilever has no encoder and is not
     * modeled.
     *
     * Dynamics. The motor is a permanent-magnet DC motor; its electrical
     * time constant is neglected, so the output speed follows the PWM
     * duty with a first-order lag toward duty * no-load speed (the
     * datasheet's linear speed-torque line, unloaded). Position and speed
     * are in encoder pulses of the output shaft: 440 rpm * 75 / 60 s =
     * 550 pulses/s. A signed duty stands for the relay direction (positive:
     * Q3, towards the rack) and the PWM magnitude.
     *
     * PROJECT-DEFINED, not source data: the 0.05 s mechanical time
     * constant (no sheet gives the rotor or spindle inertia); the unloaded
     * speed (the spindle's friction is not given, so the carriage moves at
     * most this fast); the travel envelope [0, 2000] pulses (0 is the
     * reference switch I1; the sheets give no end-stop position, and 2000
     * lies 28 pulses past the farthest row X_3); the 0.01 s control
     * period; the task ('Carriage Positioned At Target': the 5-pulse
     * positioning band, held 0.5 s, within the 10 s deadline);
     * start and target positions drawn between X_0 and X_3 with the
     * carriage at rest and the motor off.
     */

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
        doc /* A reading to a given precision: x rounded to the nearest multiple
         * of step, step*floor(x/step + 0.5), so it is off by at most step/2.
         * The linear extraction reads quantize(x, step) as x with a reading
         * error of at most step/2. */
        in x : Real;
        in step : Real;
        return value : Real;
    }

    item def CarriagePhysicalState {
        attribute positionPulses : Real;
        attribute speedPulsesPerSecond : Real;
    }

    port def CarriagePhysicalStatePort {
        in item physical : CarriagePhysicalState;
    }

    item def EncoderReading {
        attribute positionPulses : Real;
    }

    port def EncoderSensorPort {
        in item reading : EncoderReading;
    }

    item def DriveCommand {
        attribute duty : Real;
    }

    port def DriveCommandPort {
        in item command : DriveCommand;
    }

    // Source data recorded for reference; not part of the executed system.
    part def WarehouseCalibration {
        // HBW Table 1, predefined values, in encoder pulses from the
        // reference position.
        attribute conveyorBeltHorizontalPulses : Real = 10.0;
        attribute firstRowHorizontalPulses : Real = 760.0;
        attribute secondRowHorizontalPulses : Real = 1365.0;
        attribute thirdRowHorizontalPulses : Real = 1972.0;
        attribute conveyorBeltVerticalPulses : Real = 729.0;
        attribute topLevelVerticalPulses : Real = 85.0;
        attribute middleLevelVerticalPulses : Real = 460.0;
        attribute bottomLevelVerticalPulses : Real = 850.0;
    }

    part def EncoderMotorRatings {
        // ENCODER MOTOR datasheet and HBW "Technical data".
        attribute ratedVoltageVolts : ElectricPotentialDifferenceValue = 24.0 [V];
        attribute maximumOutputPowerWatts : PowerValue = 2.03 [W];
        attribute stallCurrentAmperes : ElectricCurrentValue = 0.6 [A];
        attribute gearRatio : Real = 25.0;
        attribute pulsesPerOutputRevolution : Real = 75.0;
        attribute maximumEncoderFrequencyHertz : FrequencyValue = 1000.0 [Hz];
    }

    part def TravelLimits {
        attribute minimumPositionPulses : Real;
        attribute maximumPositionPulses : Real;
        // The encoder's 1 kHz maximum: a faster carriage loses counts.
        attribute maximumSpeedPulsesPerSecond : Real;
        attribute minimumDuty : Real;
        attribute maximumDuty : Real;
    }

    part def HorizontalAxisPlant {
        attribute positionPulses : Real;
        attribute speedPulsesPerSecond : Real;

        attribute noLoadSpeedPulsesPerSecond : Real;
        attribute mechanicalTimeConstantSeconds : DurationValue;
        attribute stepDurationSeconds : DurationValue;

        port drivePort : DriveCommandPort;
        port physicalStatePort : ~CarriagePhysicalStatePort;

        action step {
            in dt : Real;

            // Each #ContinuousHold assignment gives its state's time
            // derivative, with the PWM duty held over the step.
            #ContinuousHold assign positionPulses := speedPulsesPerSecond;
            #ContinuousHold assign speedPulsesPerSecond :=
                (noLoadSpeedPulsesPerSecond * drivePort.command.duty - speedPulsesPerSecond) /
                mechanicalTimeConstantSeconds;
        }

        bind physicalStatePort.physical.positionPulses = positionPulses;
        bind physicalStatePort.physical.speedPulsesPerSecond = speedPulsesPerSecond;
    }

    part def HorizontalEncoder {
        // The PLC's counter on B1/B2 counts whole pulses from the reference
        // position, so it reports floor(position): at most one pulse below
        // the true position. Read as quantize(position - resolution/2,
        // resolution), within half a pulse of position - 1/2 pulse, which
        // encloses floor(position). The speed is not measured.
        attribute positionPulses : Real;
        attribute resolutionPulses : Real;

        port plantPort : CarriagePhysicalStatePort;
        port upstreamPort : ~EncoderSensorPort;

        action step {
            in dt : Real;

            assign positionPulses :=
                quantize(plantPort.physical.positionPulses - resolutionPulses / 2.0, resolutionPulses);

            item reading : EncoderReading;
            assign reading.positionPulses := positionPulses;
            send reading via upstreamPort;
        }
    }

    part def AxisDriver {
        // Relay (direction) and PWM output of the adapter board: the signed
        // duty is clipped to full drive in either direction.
        attribute proposedDuty : Real;
        attribute executedDuty : Real;

        port proposalPort : DriveCommandPort;
        port drivePort : ~DriveCommandPort;

        exhibit state driverBehavior {
            entry; then waiting;
            state waiting;

            transition above_full_drive
                first waiting
                accept proposal : DriveCommand via proposalPort
                if proposal.duty > 1.0
                do action {
                    assign proposedDuty := proposal.duty;
                    assign executedDuty := 1.0;
                }
                then waiting;

            transition below_full_drive
                first waiting
                accept proposal : DriveCommand via proposalPort
                if proposal.duty < 0.0 - 1.0
                do action {
                    assign proposedDuty := proposal.duty;
                    assign executedDuty := 0.0 - 1.0;
                }
                then waiting;

            transition inside_full_drive
                first waiting
                accept proposal : DriveCommand via proposalPort
                if proposal.duty <= 1.0 and
                   proposal.duty >= 0.0 - 1.0
                do action {
                    assign proposedDuty := proposal.duty;
                    assign executedDuty := proposal.duty;
                }
                then waiting;
        }

        bind drivePort.command.duty = executedDuty;
    }

    part def AxisController {
        // Parts the controller's #NeuralRequirement names.
        ref part limits : TravelLimits;
        ref part plant : HorizontalAxisPlant;

        attribute targetPositionPulses : Real;
        attribute positionTolerancePulses : Real;
        attribute episodeDeadlineSeconds : DurationValue;
        attribute requiredHoldSeconds : DurationValue;
        attribute lastProposedDuty : Real;

        port sensorPort : EncoderSensorPort;
        port proposalPort : ~DriveCommandPort;

        #Neural action def Policy {
            in positionPulses : Real;
            in previousDuty : Real;
            in targetPositionPulses : Real;
            in #Completion done : Boolean;

            out duty : Real;
        }

        #NeuralRequirement requirement 'Shield Admits Duty' {
            subject p : Policy;
            // What the shield guarantees: the duty is within the driver's
            // range, and the carriage stays within its travel and below the
            // encoder's counting rate over the whole hold this duty starts.
            //
            // Reset hold: the plant advances one hold with the motor off
            // before the controller's first decision takes effect; the
            // extraction gives it this requirement's hold bounds. We deem it
            // safe: the carriage starts at rest between X_0 and X_3, so it
            // does not move. If the start speed or initial duty ever varies,
            // revisit this choice.
            require constraint {
                p.duty >= limits.minimumDuty and
                p.duty <= limits.maximumDuty and
                holdMin(plant.positionPulses) >= limits.minimumPositionPulses and
                holdMax(plant.positionPulses) <= limits.maximumPositionPulses and
                holdMin(plant.speedPulsesPerSecond) >= 0.0 - limits.maximumSpeedPulsesPerSecond and
                holdMax(plant.speedPulsesPerSecond) <= limits.maximumSpeedPulsesPerSecond
            }
        }

        action step {
            in dt : Real;

            item reading : EncoderReading;
            accept reading : EncoderReading via sensorPort.reading;

            action policyCall : Policy {
                in positionPulses := reading.positionPulses;
                in previousDuty := lastProposedDuty;
                in targetPositionPulses := targetPositionPulses;
                in done :=
                    reading.positionPulses >= targetPositionPulses - positionTolerancePulses and
                    reading.positionPulses <= targetPositionPulses + positionTolerancePulses;
            }

            assign lastProposedDuty := policyCall.duty;
            item command : DriveCommand;
            assign command.duty := policyCall.duty;
            send command via proposalPort;
        }
    }

    part def HorizontalAxisControlSystem {
        part limits : TravelLimits;
        part plant : HorizontalAxisPlant;
        part encoder : HorizontalEncoder;
        part driver : AxisDriver;
        part controller : AxisController;

        flow from plant.physicalStatePort to encoder.plantPort;
        connect encoder.upstreamPort to controller.sensorPort;
        bind controller.limits = limits;
        bind controller.plant = plant;
        connect controller.proposalPort to driver.proposalPort;
        flow from driver.drivePort to plant.drivePort;

        attribute currentTimeSeconds : DurationValue = 0.0 [s];
        attribute stepDurationSeconds : DurationValue = 0.01 [s];

        action step {
            in dt : Real;
            #ContinuousRate assign currentTimeSeconds :=
                currentTimeSeconds + stepDurationSeconds;
        }

        #Prohibition
        requirement def 'Carriage Within Travel' {
            doc /* The carriage stays between the reference switch and the
             * end of its travel past the far row. */
            subject s : HorizontalAxisControlSystem;
            require constraint {
                s.plant.positionPulses >= s.limits.minimumPositionPulses and
                s.plant.positionPulses <= s.limits.maximumPositionPulses
            }
        }

        #Prohibition
        requirement def 'Encoder Counting Rate Not Exceeded' {
            doc /* The encoder's pulse rate stays within its 1 kHz rating, so
             * the PLC counter loses no pulses. */
            subject s : HorizontalAxisControlSystem;
            require constraint {
                s.plant.speedPulsesPerSecond >= 0.0 - s.limits.maximumSpeedPulsesPerSecond and
                s.plant.speedPulsesPerSecond <= s.limits.maximumSpeedPulsesPerSecond
            }
        }

        #Prohibition
        requirement def 'Executed Duty Within Drive Range' {
            subject s : HorizontalAxisControlSystem;
            require constraint {
                s.driver.executedDuty >= s.limits.minimumDuty and
                s.driver.executedDuty <= s.limits.maximumDuty
            }
        }

        // The task, in the STL library's operators (tools/dstl/sysml/STL.sysml):
        // a goal on the run from its start, not an invariant. The carriage
        // reaches the target's band and stays in it for the required hold,
        // all within the episode's deadline. It states the true position; the
        // controller's #Completion input is its view of the same band, read
        // through the encoder.
        #Completion
        requirement def 'Carriage Positioned At Target' {
            subject s : HorizontalAxisControlSystem;
            require constraint {
                STL::eventually(0.0,
                    s.controller.episodeDeadlineSeconds - s.controller.requiredHoldSeconds,
                    { STL::always(0.0, s.controller.requiredHoldSeconds,
                        { s.plant.positionPulses >=
                              s.controller.targetPositionPulses - s.controller.positionTolerancePulses and
                          s.plant.positionPulses <=
                              s.controller.targetPositionPulses + s.controller.positionTolerancePulses }) })
            }
        }

        #Obligation
        requirement def 'Controller Delivers Selected Duty' {
            subject s : HorizontalAxisControlSystem;
            require constraint {
                s.currentTimeSeconds > 0.0 implies
                    s.driver.executedDuty == s.controller.lastProposedDuty
            }
        }
    }

    part system : HorizontalAxisControlSystem {
        part :>> limits {
            attribute :>> minimumPositionPulses = 0.0;
            attribute :>> maximumPositionPulses = 2000.0;
            attribute :>> maximumSpeedPulsesPerSecond = 1000.0;
            attribute :>> minimumDuty = -1.0;
            attribute :>> maximumDuty = 1.0;
        }

        part :>> plant {
            // Episode start position (#ScenarioInput), drawn from the range in
            // startConstraints below; the carriage starts at rest.
            #ScenarioInput attribute :>> positionPulses = 10.0;
            attribute :>> speedPulsesPerSecond = 0.0;
            attribute :>> noLoadSpeedPulsesPerSecond = 550.0;
            attribute :>> mechanicalTimeConstantSeconds = 0.05 [s];
            attribute :>> stepDurationSeconds = 0.01 [s];
        }

        part :>> encoder {
            attribute :>> positionPulses = 10.0;
            attribute :>> resolutionPulses = 1.0;
        }

        part :>> driver {
            attribute :>> proposedDuty = 0.0;
            attribute :>> executedDuty = 0.0;
        }

        part :>> controller {
            #ScenarioInput attribute :>> targetPositionPulses = 760.0;
            attribute :>> positionTolerancePulses = 5.0;
            attribute :>> episodeDeadlineSeconds = 10.0 [s];
            attribute :>> requiredHoldSeconds = 0.5 [s];
            attribute :>> lastProposedDuty = 0.0;
        }

        // Start and target between the conveyor belt (X_0) and the third
        // row (X_3) of HBW Table 1.
        #ScenarioConstraint constraint startConstraints {
            plant.positionPulses >= 10.0 and
            plant.positionPulses <= 1972.0
        }

        #ScenarioConstraint constraint scenarioConstraints {
            controller.targetPositionPulses >= 10.0 and
            controller.targetPositionPulses <= 1972.0 and
            plant.stepDurationSeconds == stepDurationSeconds
        }
    }
}
