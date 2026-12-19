package GEMDcMotorSpeedControlTemporary {
    private import ScalarValues::*;
    private import ISQ::*;
    private import SI::*;
    private import Quantities::*;
    private import MeasurementReferences::*;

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

    #AnalyticFunction calc def quantize {
        doc /* A reading to a given precision: x rounded to the nearest multiple
         * of step, step*floor(x/step + 0.5), so it is off by at most step/2.
         * The linear extraction reads quantize(x, step) as x with a reading
         * error of at most step/2. */
        in x : Real;
        in step : Real;
        return value : Real;
    }

    // TEMPORARY: the GEM DC motor written in the part/step-action style of
    // the pendulum and the discrete models, so the shared extractor reads it.
    // Plant equations and parameter values are those of
    // sysml-models/gem-dc-motor/model.sysml. Task progress, rewards and the
    // u/u_sup observations are not ported.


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

    item def MotorReading {
        attribute omega : Real;
        attribute torque : Real;
        attribute i : Real;
    }

    port def MotorSensorPort {
        in item reading : MotorReading;
    }

    item def MotorPhysicalState {
        attribute speedRadiansPerSecond : AngularVelocityValue;
        attribute currentAmperes : ElectricCurrentValue;
    }

    port def MotorPhysicalStatePort {
        in item physical : MotorPhysicalState;
    }

    item def DriveCommand {
        attribute normalizedAction : Real;
    }

    port def DriveCommandPort {
        in item command : DriveCommand;
    }

    item def ArmatureVoltage {
        attribute volts : ElectricPotentialDifferenceValue;
    }

    port def ArmatureVoltagePort {
        in item command : ArmatureVoltage;
    }

    part def DcMotorPlant {
        attribute speedRadiansPerSecond : AngularVelocityValue;
        attribute currentAmperes : ElectricCurrentValue;

        attribute armatureResistanceOhms : ResistanceValue;
        attribute armatureInductanceHenries : InductanceValue;
        attribute permanentMagnetFluxWebers : MagneticFluxValue;
        attribute rotorInertiaKilogramMetersSquared : MomentOfInertiaValue;
        attribute loadInertiaKilogramMetersSquared : MomentOfInertiaValue;
        attribute resistingTorqueNewtonMeters : TorqueValue;
        attribute currentLimitAmperes : ElectricCurrentValue;
        attribute stepDurationSeconds : DurationValue;

        port armaturePort : ArmatureVoltagePort;
        port physicalStatePort : ~MotorPhysicalStatePort;

        action step {
            in dt : Real;

            // Each #ContinuousHold assignment gives its state's time
            // derivative, with the armature voltage held over the step.
            #ContinuousHold assign speedRadiansPerSecond :=
                (permanentMagnetFluxWebers * currentAmperes - resistingTorqueNewtonMeters) /
                (rotorInertiaKilogramMetersSquared + loadInertiaKilogramMetersSquared);
            #ContinuousHold assign currentAmperes :=
                (armaturePort.command.volts - armatureResistanceOhms * currentAmperes -
                 permanentMagnetFluxWebers * speedRadiansPerSecond) / armatureInductanceHenries;
        }

        bind physicalStatePort.physical.speedRadiansPerSecond = speedRadiansPerSecond;
        bind physicalStatePort.physical.currentAmperes = currentAmperes;
    }

    part def MotorSensor {
        attribute omega : Real;
        attribute torque : Real;
        attribute i : Real;
        attribute speedScaleRadiansPerSecond : AngularVelocityValue;
        attribute torqueScaleNewtonMeters : TorqueValue;
        attribute currentScaleAmperes : ElectricCurrentValue;
        attribute permanentMagnetFluxWebers : MagneticFluxValue;
        // Sensor precision (datasheet accuracy): each reading is within
        // this much of the true value.
        attribute speedPrecisionRadiansPerSecond : AngularVelocityValue;
        attribute currentPrecisionAmperes : ElectricCurrentValue;

        // The sensor reads the plant state through its flow, so each reading
        // is of the state at the start of the tick: the reading is one hold
        // old when the command decided on it is held, as in every model.
        port plantPort : MotorPhysicalStatePort;
        port upstreamPort : ~MotorSensorPort;

        action step {
            in dt : Real;

            // Each reading to its sensor's precision; torque is computed from
            // the measured current.
            assign omega := quantize(plantPort.physical.speedRadiansPerSecond, 2.0 * speedPrecisionRadiansPerSecond) /
                speedScaleRadiansPerSecond;
            assign torque := permanentMagnetFluxWebers *
                quantize(plantPort.physical.currentAmperes, 2.0 * currentPrecisionAmperes) / torqueScaleNewtonMeters;
            assign i := quantize(plantPort.physical.currentAmperes, 2.0 * currentPrecisionAmperes) / currentScaleAmperes;

            item reading : MotorReading;
            assign reading.omega := omega;
            assign reading.torque := torque;
            assign reading.i := i;
            send reading via upstreamPort;
        }
    }

    part def DriveBridge {
        attribute supplyVoltageVolts : ElectricPotentialDifferenceValue;
        attribute proposedAction : Real;
        attribute executedVoltage : ElectricPotentialDifferenceValue;

        port proposalPort : DriveCommandPort;
        port drivePort : ~ArmatureVoltagePort;

        // The H-bridge clips the normalized action to [-1, 1]; the armature
        // voltage is supply * (firstDuty - secondDuty) = supply * action.

        exhibit state bridgeBehavior {
            entry; then waiting;
            state waiting;

            transition above_full_drive
                first waiting
                accept proposal : DriveCommand via proposalPort
                if proposal.normalizedAction > 1.0
                do action {
                    assign proposedAction := proposal.normalizedAction;
                    assign executedVoltage := supplyVoltageVolts;
                }
                then waiting;

            transition below_full_drive
                first waiting
                accept proposal : DriveCommand via proposalPort
                if proposal.normalizedAction < 0.0 - 1.0
                do action {
                    assign proposedAction := proposal.normalizedAction;
                    assign executedVoltage := -supplyVoltageVolts;
                }
                then waiting;

            transition inside_full_drive
                first waiting
                accept proposal : DriveCommand via proposalPort
                if proposal.normalizedAction <= 1.0 and
                   proposal.normalizedAction >= 0.0 - 1.0
                do action {
                    assign proposedAction := proposal.normalizedAction;
                    assign executedVoltage := supplyVoltageVolts * proposal.normalizedAction;
                }
                then waiting;
        }

        bind drivePort.command.volts = executedVoltage;
    }

    part def MotorController {
        // Parts the controller's #NeuralRequirement names.
        ref part plant : DcMotorPlant;

        attribute normalizedSpeedReference : Real;
        attribute normalizedSpeedTolerance : Real;
        // TaskParameters of the source model.
        attribute episodeDeadlineSeconds : DurationValue;
        attribute requiredHoldSeconds : DurationValue;
        attribute lastProposedAction : Real;

        port sensorPort : MotorSensorPort;
        port proposalPort : ~DriveCommandPort;

        #Neural action def Policy {
            in omega : Real;
            in torque : Real;
            in i : Real;
            in normalizedSpeedReference : Real;
            in #Completion done : Boolean;

            out normalizedAction : Real;
        }

        #NeuralRequirement requirement 'Shield Admits Drive' {
            subject p : Policy;
            // What the shield guarantees: the action is within the bridge
            // range, and the armature current stays within its limit over the
            // whole hold this action starts.
            require constraint {
                p.normalizedAction >= 0.0 - 1.0 and
                p.normalizedAction <= 1.0 and
                holdMin(plant.currentAmperes) >= -plant.currentLimitAmperes and
                holdMax(plant.currentAmperes) <= plant.currentLimitAmperes
            }
        }

        action step {
            in dt : Real;

            item reading : MotorReading;
            accept reading : MotorReading via sensorPort.reading;

            action policyCall : Policy {
                in omega := reading.omega;
                in torque := reading.torque;
                in i := reading.i;
                in normalizedSpeedReference := normalizedSpeedReference;
                in done :=
                    reading.omega >= normalizedSpeedReference - normalizedSpeedTolerance and
                    reading.omega <= normalizedSpeedReference + normalizedSpeedTolerance;
            }

            assign lastProposedAction := policyCall.normalizedAction;
            item command : DriveCommand;
            assign command.normalizedAction := policyCall.normalizedAction;
            send command via proposalPort;
        }
    }

    part def DcMotorSpeedControlSystem {
        part plant : DcMotorPlant;
        part sensor : MotorSensor;
        part bridge : DriveBridge;
        part controller : MotorController;

        flow from plant.physicalStatePort to sensor.plantPort;
        connect sensor.upstreamPort to controller.sensorPort;
        bind controller.plant = plant;
        connect controller.proposalPort to bridge.proposalPort;
        flow from bridge.drivePort to plant.armaturePort;

        attribute currentTimeSeconds : DurationValue = 0.0 [s];
        attribute stepDurationSeconds : DurationValue = 0.0001 [s];

        action step {
            in dt : Real;
            #ContinuousRate assign currentTimeSeconds :=
                currentTimeSeconds + stepDurationSeconds;
        }

        #Prohibition
        requirement def 'Current Limit Not Exceeded' {
            doc /* The armature current shall remain within its limit. */
            subject s : DcMotorSpeedControlSystem;
            require constraint {
                s.plant.currentAmperes >= -s.plant.currentLimitAmperes and
                s.plant.currentAmperes <= s.plant.currentLimitAmperes
            }
        }
    }

    part system : DcMotorSpeedControlSystem {
        part :>> plant {
            // Episode start speed (#ScenarioInput), drawn from the range in
            // startConstraints below; the default is rest. Current starts at 0.
            #ScenarioInput attribute :>> speedRadiansPerSecond = 0.0 [rad/s];
            attribute :>> currentAmperes = 0.0 [A];
            attribute :>> armatureResistanceOhms = 0.016 ['Ω'];
            attribute :>> armatureInductanceHenries = 0.000019 [H];
            attribute :>> permanentMagnetFluxWebers = 0.165 [Wb];
            attribute :>> rotorInertiaKilogramMetersSquared = 0.025 [kg*m^2];
            attribute :>> loadInertiaKilogramMetersSquared = 0.0001 [kg*m^2];
            attribute :>> resistingTorqueNewtonMeters = 0.0 [N*m];
            attribute :>> currentLimitAmperes = 210.0 [A];
            attribute :>> stepDurationSeconds = 0.0001 [s];
        }

        part :>> sensor {
            attribute :>> omega = 0.0;
            attribute :>> torque = 0.0;
            attribute :>> i = 0.0;
            attribute :>> speedScaleRadiansPerSecond = 400.0 [rad/s];
            attribute :>> torqueScaleNewtonMeters = 38.0 [N*m];
            attribute :>> currentScaleAmperes = 210.0 [A];
            attribute :>> permanentMagnetFluxWebers = 0.165 [Wb];
            // The source (gym-electric-motor) simulates no sensors; stand-ins:
            // speed: resolver with an AD2S1210 converter, 16-bit at 10.24 MHz,
            // velocity accuracy +-16 LSB = +-0.48 rad/s (AD2S1210-EP data sheet);
            // current: LEM LF 210-S, total error +-0.2 % of 200 A = +-0.4 A at
            // 25 C (LEM data sheet v7, p. 4).
            attribute :>> speedPrecisionRadiansPerSecond = 0.48 [rad/s];
            attribute :>> currentPrecisionAmperes = 0.4 [A];
        }

        part :>> bridge {
            attribute :>> supplyVoltageVolts = 60.0 [V];
            attribute :>> proposedAction = 0.0;
            attribute :>> executedVoltage = 0.0 [V];
        }

        part :>> controller {
            #ScenarioInput attribute :>> normalizedSpeedReference = 0.0;
            attribute :>> normalizedSpeedTolerance = 0.05;
            attribute :>> episodeDeadlineSeconds = 1.0 [s];
            attribute :>> requiredHoldSeconds = 0.1 [s];
            attribute :>> lastProposedAction = 0.0;
        }

        // Randomized episode start: the speed is drawn uniformly within
        // 250 rad/s either way. (2026-11-17: was 300. The first hold runs at
        // the initial 0 V before the first decision; from 300 rad/s the
        // back-EMF drives 250 A, over the 210 A limit. 250 rad/s is the
        // largest 10 rad/s step that stays within it (208 A), with the
        // shield admitting an action at every start.)
        #ScenarioConstraint constraint startConstraints {
            plant.speedRadiansPerSecond >= -250.0 and
            plant.speedRadiansPerSecond <= 250.0
        }

        #ScenarioConstraint constraint scenarioConstraints {
            controller.normalizedSpeedReference >= 0.0 - 0.75 and
            controller.normalizedSpeedReference <= 0.75 and
            plant.stepDurationSeconds == stepDurationSeconds
        }
    }
}
