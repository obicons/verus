package QuanserCoupledTanks {
    private import ScalarValues::*;
    private import ISQ::*;
    private import SI::*;
    private import Quantities::*;
    private import MeasurementReferences::*;
    private import RealFunctions::sqrt;
    private import TrigFunctions::pi;

    // CLARITY annotations used by the standalone reference models.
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

    // Units used by the source that the SI library does not predefine,
    // defined the way SI.sysml defines its own prefixed units.
    attribute <cm> centimetre : LengthUnit {
        :>> unitConversion : ConversionByPrefix { :>> prefix = SIPrefixes::centi; :>> referenceUnit = m; }
    }
    attribute <kPa> kilopascal : PressureUnit {
        :>> unitConversion : ConversionByPrefix { :>> prefix = SIPrefixes::kilo; :>> referenceUnit = Pa; }
    }

    /*
     * SOURCE PROVENANCE -- comments only; no executable semantics
     *
     * WORKBOOK -- Quanser, Coupled Tanks Experiment for MATLAB/Simulink
     * Users, v1.0, copyright 2013, Apkarian, Lacheray and Abdossalami.
     * Manufacturer-authored courseware, distributed by made-for-science:
     * https://www.made-for-science.com/en/quanser/?df=made-for-science-quanser-coupled-tanks-coursewarestud-matlab.pdf
     * Sections 2.1.2 and 2.1.5: tank mass balances, Fi1=Kp*Vp,
     * Fi2=Fo1, vo1=sqrt(2*g*L1), vo2=sqrt(2*g*L2).
     * Section 2.2, equations 2.12/2.13: Foi=Aoi*voi.
     * Sections 4.1.1 and 4.3.2: configuration-2 reference experiment.
     * Sections 5.1/5.3 identify s_tanks_2.mdl, setup_lab_tanks.m,
     * and config_coupled_tanks.m as the companion simulation/setup files.
     * Section 3.3.3: stop the controller when EITHER level exceeds 27 cm.
     *
     * LABVIEW WORKBOOK -- same authors, Quanser, v1.2, copyright 2013:
     * https://www.made-for-science.com/en/quanser/?df=made-for-science-quanser-coupled-tanks-coursewarestud-labview.pdf
     * Section 4.3.3, PDF page 23: configuration-2 / Tank-2 implementation;
     * both-tank 27 cm watchdog and 2.5 Hz feedback filters.
     *
     * MANUAL -- Quanser, Coupled Tanks User Manual, v1.0, copyright 2012.
     * https://www.made-for-science.com/en/quanser/?df=made-for-science-quanser-coupled-tanks-usermanual.pdf
     * Table 3.1: numerical hardware/geometry/sensor parameters.
     * Table 5.1: configuration 2, pump -> tank 1 -> tank 2 -> basin;
     * both outlet inserts medium. Section 5.2: disturbance tap closed.
     * Section 2.2.4 and section 6: linear level sensing and calibration.
     *
     * DATASHEET -- manufacturer corroboration, rounded dimensions:
     * https://www.quanser.com/wp-content/uploads/2017/04/Quanser-Coupled-Tanks-System-Datasheet-v1.3.pdf
     *
     * RELATED SIMULATION -- Quanser's separate Tank-1 MPC example:
     * https://www.mathworks.com/matlabcentral/fileexchange/122052-model-predictive-control-for-the-quanser-coupled-tanks
     * https://www.quanser.com/blog/mathworks-blog/leveraging-the-mathworks-model-predictive-control-toolbox-for-the-quanser-coupled-tanks-system/
     * Its 10 ms MPC clock, 0..25 cm output range and 0..22 V input
     * range are not substituted for configuration 2 or hardware ratings.
     * Its bounded input/output form informs the project ranges below. Our
     * adopted bounds are documented choices, not its complete configuration.
     * Its QLabs version adds sensor noise and pump delay. Their numeric
     * definitions were not recovered. Our zero-noise/delay baseline is a
     * project assumption, not a recovered QLabs setting.
     *
     * Units retain the manufacturer's cm, cm3, V and seconds. Circle
     * areas and division of the printed mass balances by tank area are
     * algebraic transcriptions, not new physical assumptions. sqrt and pi
     * use the official mathematical library. The Bernoulli expressions have
     * their source domain of nonnegative water levels; no clipping or
     * overflow/reset rule has been invented.
     *
     * PROJECT-DEFINED, not source equations -- BENCHMARK_CHOICES.md / .json:
     * Tank 2 is estimated to share Tank 1's 4.445 cm inside diameter. The
     * fixed 15 cm task, 0.3 cm band, 5 s hold, 120 s episode, [0,25] cm
     * levels, 0..12 V pump range, initial 10 cm levels, the 0.1 s control
     * period with the pump voltage held over each interval, zero pump
     * voltage at reset, ideal zero-noise/zero-delay measurement with zero
     * sensor offsets, the learned-controller safety contract and the chosen
     * action-execution ordering. Source reference waveform, 27 cm watchdog,
     * filter cutoff and hardware ratings remain separate data below.
     * K_AMP=3 is not multiplied into pump-terminal voltage a second time.
     */

    // Physical state, sensor reading, proposed voltage and executed voltage
    // are distinct symbols.

    // holdMin(x) and holdMax(x): the lowest and highest value of the stepped
    // state x over the whole hold that the decision's command starts. A
    // #NeuralRequirement bounds them; the extraction gives each a hold envelope.
    #AnalyticFunction calc def quantize {
        doc /* A reading to a given precision: x rounded to the nearest multiple
         * of step, step*floor(x/step + 0.5), so it is off by at most step/2. */
        in x : Real;
        in step : Real;
        return value : Real;
    }

    calc def holdMin {
        in x : ScalarQuantityValue;
        return value : ScalarQuantityValue;
    }

    calc def holdMax {
        in x : ScalarQuantityValue;
        return value : ScalarQuantityValue;
    }

    item def TankPhysicalState {
        attribute tank1LevelCentimeters : LengthValue;
        attribute tank2LevelCentimeters : LengthValue;
    }

    port def TankPhysicalStatePort {
        in item physical : TankPhysicalState;
    }

    item def LevelReading {
        // A reported reading is distinct from the physical state.
        attribute tank1LevelCentimeters : LengthValue;
        attribute tank2LevelCentimeters : LengthValue;
    }

    port def LevelSensorPort {
        in item reading : LevelReading;
    }

    item def PumpVoltageCommand {
        attribute volts : ElectricPotentialDifferenceValue;
    }

    port def PumpVoltagePort {
        in item command : PumpVoltageCommand;
    }

    // Source data recorded for reference; not part of the executed system.
    part def HardwareRatings {
        // MANUAL table 3.1. Peak is not a continuous voltage permission.
        attribute pumpMaximumContinuousVoltageVolts : ElectricPotentialDifferenceValue = 12.0 [V];
        attribute pumpPeakVoltageVolts : ElectricPotentialDifferenceValue = 22.0 [V];
        attribute tank1HeightCentimeters : LengthValue = 30.0 [cm];
        attribute tank2HeightCentimeters : LengthValue = 30.0 [cm];
        attribute sensorPressureMinimumKilopascals : PressureValue = 0.0 [kPa];
        attribute sensorPressureMaximumKilopascals : PressureValue = 6.89 [kPa];
        // MANUAL section 2.2.4: conditioned sensor signal 0..5 V.
        attribute sensorMinimumOutputVolts : ElectricPotentialDifferenceValue = 0.0 [V];
        attribute sensorMaximumOutputVolts : ElectricPotentialDifferenceValue = 5.0 [V];
    }

    part def WorkbookReferenceExperiment {
        // WORKBOOK section 4.1.1, configuration 2 / bottom tank.
        attribute tank2OperatingLevelCentimeters : LengthValue = 15.0 [cm];
        attribute referenceAmplitudeCentimeters : LengthValue = 1.0 [cm];
        attribute maximumOvershootPercent : Real = 10.0;
        attribute settlingBandFraction : Real = 0.02;
        attribute maximumSettlingTimeSeconds : DurationValue = 20.0 [s];
        attribute steadyStateErrorCentimeters : LengthValue = 0.0 [cm];
        // WORKBOOK section 4.3.2. These are reference-test settings,
        // not a controller clock, completion dwell or training deadline.
        attribute referenceFrequencyHertz : FrequencyValue = 0.02 [Hz];
        attribute simulationDurationSeconds : DurationValue = 120.0 [s];
        // WORKBOOK section 5.2: K_AMP=3 unless the amplifier differs.
        // PumpVoltageCommand already denotes voltage AT THE PUMP.
        attribute suggestedAmplifierGainVoltsPerVolt : Real = 3.0;
    }

    part def WorkbookWatchdogReference {
        // LABVIEW WORKBOOK section 4.3.3; MATLAB WORKBOOK section 3.3.3.
        // Source facts only. Filtering and physical stopping are not implemented.
        attribute stopLevelCentimeters : LengthValue = 27.0 [cm];
        attribute levelFilterCutoffHertz : FrequencyValue = 2.5 [Hz];
    }

    requirement def 'Workbook High Level Stop' {
        doc /* Source: LABVIEW WORKBOOK 4.3.3 / MATLAB WORKBOOK 3.3.3.
         * Declarative stop-response condition, recorded for reference and not
         * part of the executed system. Strictly beyond 27 cm triggers the
         * source rule. A stopped controller does not certify future levels. */
        subject reading : LevelReading;
        in reference : WorkbookWatchdogReference;
        in controllerStopped : Boolean;
        require constraint {
            (reading.tank1LevelCentimeters > reference.stopLevelCentimeters or
             reading.tank2LevelCentimeters > reference.stopLevelCentimeters)
            implies controllerStopped
        }
    }

    part def CoupledTankPlant {
        // Physical state.
        attribute tank1LevelCentimeters : LengthValue;
        attribute tank2LevelCentimeters : LengthValue;

        // MANUAL table 3.1 for tank 1; tank 2 uses our symmetry estimate.
        attribute tank1InsideDiameterCentimeters : LengthValue;
        attribute tank2InsideDiameterCentimeters : LengthValue;
        attribute pumpFlowCubicCentimetersPerSecondPerVolt : ScalarQuantityValue;
        attribute gravityCentimetersPerSecondSquared : AccelerationValue;
        // MANUAL tables 3.1 and 5.1: both configuration-2 outlets medium.
        attribute tank1OutletDiameterCentimeters : LengthValue;
        attribute tank2OutletDiameterCentimeters : LengthValue;
        attribute stepDurationSeconds : DurationValue;
        // Numerical integration step for this nonlinear hold (RK4).
        attribute integrationStepSeconds : DurationValue;

        port pumpPort : PumpVoltagePort;
        port physicalStatePort : ~TankPhysicalStatePort;

        action step {
            in dt : Real;

            // Continuous plant: each #ContinuousHold assignment gives its
            // state's time derivative (WORKBOOK mass balances, Fi1=Kp*Vp,
            // Fi2=Fo1, Bernoulli outflows), with the pump voltage held over
            // the step. The square-root outflows make the hold nonlinear.
            #ContinuousHold assign tank1LevelCentimeters :=
                (pumpFlowCubicCentimetersPerSecondPerVolt * pumpPort.command.volts -
                 pi * tank1OutletDiameterCentimeters * tank1OutletDiameterCentimeters / 4.0 *
                 sqrt(2.0 * gravityCentimetersPerSecondSquared * tank1LevelCentimeters)) /
                (pi * tank1InsideDiameterCentimeters * tank1InsideDiameterCentimeters / 4.0);
            #ContinuousHold assign tank2LevelCentimeters :=
                (pi * tank1OutletDiameterCentimeters * tank1OutletDiameterCentimeters / 4.0 *
                 sqrt(2.0 * gravityCentimetersPerSecondSquared * tank1LevelCentimeters) -
                 pi * tank2OutletDiameterCentimeters * tank2OutletDiameterCentimeters / 4.0 *
                 sqrt(2.0 * gravityCentimetersPerSecondSquared * tank2LevelCentimeters)) /
                (pi * tank2InsideDiameterCentimeters * tank2InsideDiameterCentimeters / 4.0);
        }

        bind physicalStatePort.physical.tank1LevelCentimeters = tank1LevelCentimeters;
        bind physicalStatePort.physical.tank2LevelCentimeters = tank2LevelCentimeters;
    }

    part def LevelSensor {
        // MANUAL section 2.2.4 and table 3.1: linear, calibrated level
        // sensing (pressure sensor at the tank bottom, 0..6.89 kPa = 1 psi,
        // conditioned to 0..5 V, 6.1 cm/V). Zero offsets and delay.
        //
        // Level precision (2026-11-17). The manuals give no accuracy figure,
        // so it is taken from standard parts (a documented stand-in):
        //  - sensor: a 1 psi gauge pressure sensor, Honeywell 26PC series,
        //    repeatability and hysteresis +-0.20 % of span (typical); 1 psi is
        //    70.28 cm of water, so +-0.1406 cm;
        //  - conversion: the manual's Quanser Q2-USB, 12-bit over a fixed
        //    +-10 V: 4.883 mV per count, 0.0298 cm at 6.1 cm/V, +-0.0149 cm.
        // Sum 0.1555 cm, rounded up: 0.156 cm. Each level reading is within
        // this of the true level. Sources: SENSOR-SPECS.md (Quanser product
        // page, Honeywell 26PC datasheet, Quanser Q2-USB documentation).
        attribute tank1LevelCentimeters : LengthValue;
        attribute tank2LevelCentimeters : LengthValue;
        attribute tank1SensorVolts : ElectricPotentialDifferenceValue;
        attribute tank2SensorVolts : ElectricPotentialDifferenceValue;
        attribute tank1CentimetersPerVolt : ScalarQuantityValue;
        attribute tank2CentimetersPerVolt : ScalarQuantityValue;
        attribute tank1OffsetVolts : ElectricPotentialDifferenceValue;
        attribute tank2OffsetVolts : ElectricPotentialDifferenceValue;
        attribute observationNoiseStandardDeviationCentimeters : LengthValue;
        attribute levelPrecisionCentimeters : LengthValue;
        attribute observationDelaySeconds : DurationValue;

        port plantPort : TankPhysicalStatePort;
        port upstreamPort : ~LevelSensorPort;

        action step {
            in dt : Real;

            // MANUAL linear calibration map: level to conditioned voltage.
            assign tank1SensorVolts :=
                plantPort.physical.tank1LevelCentimeters / tank1CentimetersPerVolt + tank1OffsetVolts;
            assign tank2SensorVolts :=
                plantPort.physical.tank2LevelCentimeters / tank2CentimetersPerVolt + tank2OffsetVolts;
            // The calibrated reading is the level to the sensor's precision.
            assign tank1LevelCentimeters :=
                quantize(plantPort.physical.tank1LevelCentimeters, 2.0 * levelPrecisionCentimeters);
            assign tank2LevelCentimeters :=
                quantize(plantPort.physical.tank2LevelCentimeters, 2.0 * levelPrecisionCentimeters);

            item reading : LevelReading;
            assign reading.tank1LevelCentimeters := tank1LevelCentimeters;
            assign reading.tank2LevelCentimeters := tank2LevelCentimeters;
            send reading via upstreamPort;
        }
    }

    part def PumpAmplifier {
        // Forward pumping at 0..12 V, the continuous rating (MANUAL table 3.1).
        attribute minimumPumpVoltageVolts : ElectricPotentialDifferenceValue;
        attribute maximumPumpVoltageVolts : ElectricPotentialDifferenceValue;
        attribute proposedVoltage : ElectricPotentialDifferenceValue;
        attribute executedVoltage : ElectricPotentialDifferenceValue;

        port proposalPort : PumpVoltagePort;
        port drivePort : ~PumpVoltagePort;

        // The command transition mirrors the item-triggered actuator pattern
        // of the reference models. The held executed voltage is applied by
        // the plant during the next step.
        exhibit state amplifierBehavior {
            entry; then waiting;
            state waiting;

            transition above_pump_limit
                first waiting
                accept proposal : PumpVoltageCommand via proposalPort
                if proposal.volts > maximumPumpVoltageVolts
                do action {
                    assign proposedVoltage := proposal.volts;
                    assign executedVoltage := maximumPumpVoltageVolts;
                }
                then waiting;

            transition below_pump_limit
                first waiting
                accept proposal : PumpVoltageCommand via proposalPort
                if proposal.volts < minimumPumpVoltageVolts
                do action {
                    assign proposedVoltage := proposal.volts;
                    assign executedVoltage := minimumPumpVoltageVolts;
                }
                then waiting;

            transition inside_pump_limit
                first waiting
                accept proposal : PumpVoltageCommand via proposalPort
                if proposal.volts <= maximumPumpVoltageVolts and
                   proposal.volts >= minimumPumpVoltageVolts
                do action {
                    assign proposedVoltage := proposal.volts;
                    assign executedVoltage := proposal.volts;
                }
                then waiting;
        }

        bind drivePort.command.volts = executedVoltage;
    }

    part def LevelController {
        // Parts the controller's #NeuralRequirement names.
        ref part amplifier : PumpAmplifier;
        ref part plant : CoupledTankPlant;

        // Task (project choices) and the safety envelope the controller
        // must respect.
        attribute targetLevelCentimeters : LengthValue;
        attribute completionToleranceCentimeters : LengthValue;
        attribute requiredHoldSeconds : DurationValue;
        attribute episodeDeadlineSeconds : DurationValue;
        attribute minimumSafeLevelCentimeters : LengthValue;
        attribute maximumTank1SafeLevelCentimeters : LengthValue;
        attribute maximumTank2SafeLevelCentimeters : LengthValue;

        attribute lastProposedVoltage : ElectricPotentialDifferenceValue;
        // Snapshot of the exact observation used to compute lastProposedVoltage.
        attribute lastObservedTank1LevelCentimeters : LengthValue;
        attribute lastObservedTank2LevelCentimeters : LengthValue;

        port sensorPort : LevelSensorPort;
        port proposalPort : ~PumpVoltagePort;

        #Neural action def Policy {
            in tank1LevelCentimeters : LengthValue;
            in tank2LevelCentimeters : LengthValue;
            in targetLevelCentimeters : LengthValue;
            in #Completion done : Boolean;

            out pumpVoltageVolts : ElectricPotentialDifferenceValue;
        }

        #NeuralRequirement requirement 'Shield Admits Pump Voltage' {
            subject p : Policy;
            // What the shield guarantees: the pump voltage is within the
            // amplifier range, and both levels stay within their limits over
            // the whole hold this voltage starts.
            //
            // Reset hold: the plant advances one hold with the zero pump
            // voltage in effect at reset before the controller's first
            // decision takes effect; the extraction gives it this
            // requirement's hold bounds. We deem it safe: one fixed run from
            // the fixed 10 cm levels, in which tank 1 drains by about 0.16 cm
            // and tank 2 barely changes over the 0.1 s hold. If the initial
            // levels or initial voltage ever vary, revisit this choice.
            require constraint {
                p.pumpVoltageVolts >= amplifier.minimumPumpVoltageVolts and
                p.pumpVoltageVolts <= amplifier.maximumPumpVoltageVolts and
                holdMin(plant.tank1LevelCentimeters) >= minimumSafeLevelCentimeters and
                holdMax(plant.tank1LevelCentimeters) <= maximumTank1SafeLevelCentimeters and
                holdMin(plant.tank2LevelCentimeters) >= minimumSafeLevelCentimeters and
                holdMax(plant.tank2LevelCentimeters) <= maximumTank2SafeLevelCentimeters
            }
        }

        action step {
            in dt : Real;

            item reading : LevelReading;
            accept reading : LevelReading via sensorPort.reading;

            action policyCall : Policy {
                in tank1LevelCentimeters := reading.tank1LevelCentimeters;
                in tank2LevelCentimeters := reading.tank2LevelCentimeters;
                in targetLevelCentimeters := targetLevelCentimeters;
                // WORKBOOK 4.1.1 level tracking, in our band form.
                in done :=
                    reading.tank2LevelCentimeters >=
                        targetLevelCentimeters - completionToleranceCentimeters and
                    reading.tank2LevelCentimeters <=
                        targetLevelCentimeters + completionToleranceCentimeters;
            }

            assign lastObservedTank1LevelCentimeters := reading.tank1LevelCentimeters;
            assign lastObservedTank2LevelCentimeters := reading.tank2LevelCentimeters;
            assign lastProposedVoltage := policyCall.pumpVoltageVolts;
            item command : PumpVoltageCommand;
            assign command.volts := policyCall.pumpVoltageVolts;
            send command via proposalPort;
        }
    }

    part def CoupledTanksSystem {
        part plant : CoupledTankPlant;
        part sensor : LevelSensor;
        part amplifier : PumpAmplifier;
        part controller : LevelController;

        flow from plant.physicalStatePort to sensor.plantPort;
        connect sensor.upstreamPort to controller.sensorPort;
        bind controller.amplifier = amplifier;
        bind controller.plant = plant;
        connect controller.proposalPort to amplifier.proposalPort;
        flow from amplifier.drivePort to plant.pumpPort;

        attribute currentTimeSeconds : DurationValue = 0.0 [s];
        attribute stepDurationSeconds : DurationValue = 0.1 [s];

        action step {
            in dt : Real;
            #ContinuousRate assign currentTimeSeconds :=
                currentTimeSeconds + stepDurationSeconds;
        }

        #Prohibition
        requirement def 'Water Levels Within Safe Range' {
            doc /* Informed by the source watchdog, geometry and related MPC
             * example. The chosen [0,25] cm range for both tanks is a project
             * operating envelope. */
            subject s : CoupledTanksSystem;
            require constraint {
                s.plant.tank1LevelCentimeters >= s.controller.minimumSafeLevelCentimeters and
                s.plant.tank1LevelCentimeters <= s.controller.maximumTank1SafeLevelCentimeters and
                s.plant.tank2LevelCentimeters >= s.controller.minimumSafeLevelCentimeters and
                s.plant.tank2LevelCentimeters <= s.controller.maximumTank2SafeLevelCentimeters
            }
        }

        #Prohibition
        requirement def 'Executed Pump Voltage Within Bounds' {
            doc /* Bounded-input form from Quanser's separate Tank-1 MPC example.
             * Our baseline chooses forward pumping at 0..12 V, using the
             * continuous rating. The 22 V peak rating is not an operating permission. */
            subject s : CoupledTanksSystem;
            require constraint {
                s.amplifier.executedVoltage >= s.amplifier.minimumPumpVoltageVolts and
                s.amplifier.executedVoltage <= s.amplifier.maximumPumpVoltageVolts
            }
        }

        #Obligation
        requirement def 'Controller Delivers Selected Pump Voltage' {
            subject s : CoupledTanksSystem;
            require constraint {
                s.currentTimeSeconds > 0.0 implies
                    s.amplifier.executedVoltage == s.controller.lastProposedVoltage
            }
        }
    }

    part system : CoupledTanksSystem {
        part :>> plant {
            // PROJECT CHOICE: initial 10 cm levels.
            attribute :>> tank1LevelCentimeters = 10.0 [cm];
            attribute :>> tank2LevelCentimeters = 10.0 [cm];

            attribute :>> tank1InsideDiameterCentimeters = 4.445 [cm];
            attribute :>> tank2InsideDiameterCentimeters = 4.445 [cm];
            attribute :>> pumpFlowCubicCentimetersPerSecondPerVolt = 3.3 [cm^3/(s*V)];
            attribute :>> gravityCentimetersPerSecondSquared = 981.0 [cm/s^2];
            attribute :>> tank1OutletDiameterCentimeters = 0.47625 [cm];
            attribute :>> tank2OutletDiameterCentimeters = 0.47625 [cm];
            attribute :>> stepDurationSeconds = 0.1 [s];
            attribute :>> integrationStepSeconds = 0.01 [s];
        }

        part :>> sensor {
            attribute :>> tank1LevelCentimeters = 10.0 [cm];
            attribute :>> tank2LevelCentimeters = 10.0 [cm];
            attribute :>> tank1SensorVolts = 0.0 [V];
            attribute :>> tank2SensorVolts = 0.0 [V];
            attribute :>> tank1CentimetersPerVolt = 6.1 [cm/V];
            attribute :>> tank2CentimetersPerVolt = 6.1 [cm/V];
            attribute :>> tank1OffsetVolts = 0.0 [V];
            attribute :>> tank2OffsetVolts = 0.0 [V];
            attribute :>> levelPrecisionCentimeters = 0.156 [cm];
            attribute :>> observationNoiseStandardDeviationCentimeters = 0.0 [cm];
            attribute :>> observationDelaySeconds = 0.0 [s];
        }

        part :>> amplifier {
            attribute :>> minimumPumpVoltageVolts = 0.0 [V];
            attribute :>> maximumPumpVoltageVolts = 12.0 [V];
            attribute :>> proposedVoltage = 0.0 [V];
            attribute :>> executedVoltage = 0.0 [V];
        }

        part :>> controller {
            #ScenarioInput attribute :>> targetLevelCentimeters = 15.0 [cm];
            attribute :>> completionToleranceCentimeters = 0.3 [cm];
            attribute :>> requiredHoldSeconds = 5.0 [s];
            attribute :>> episodeDeadlineSeconds = 120.0 [s];
            attribute :>> minimumSafeLevelCentimeters = 0.0 [cm];
            attribute :>> maximumTank1SafeLevelCentimeters = 25.0 [cm];
            attribute :>> maximumTank2SafeLevelCentimeters = 25.0 [cm];
            attribute :>> lastProposedVoltage = 0.0 [V];
            attribute :>> lastObservedTank1LevelCentimeters = 10.0 [cm];
            attribute :>> lastObservedTank2LevelCentimeters = 10.0 [cm];
        }

        #ScenarioConstraint constraint scenarioConstraints {
            controller.targetLevelCentimeters >= 15.0 and
            controller.targetLevelCentimeters <= 15.0 and
            plant.stepDurationSeconds == stepDurationSeconds
        }
    }
}
