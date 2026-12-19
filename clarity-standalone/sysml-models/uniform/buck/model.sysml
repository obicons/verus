package MathWorksBuckConverter {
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
    metadata def Termination;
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

    /*
     * SOURCE PROVENANCE -- comments only; no executable semantics
     *
     * Controlling source: MathWorks,
     * Get-State-Space-Averaged-Model-From-Buck-Converter, commit
     * d87cbd996dba61321d31546d2280a432e4027c9a, copyright 2022.
     * https://github.com/mathworks/Get-State-Space-Averaged-Model-From-Buck-Converter/tree/d87cbd996dba61321d31546d2280a432e4027c9a
     *
     * DERIVATION -- Script01_DerivationOfStateAveragingModel.mlx:
     * https://github.com/mathworks/Get-State-Space-Averaged-Model-From-Buck-Converter/blob/d87cbd996dba61321d31546d2280a432e4027c9a/Script/Script01_DerivationOfStateAveragingModel.mlx
     * Sections 2/3: on/off equations, iL/vc state order, vout=vc.
     * Section 4: duty-weighted state-space averaging; Vin is a separate
     * input and Ro the resistive load. The two scalar derivative
     * expressions below are algebraic transcriptions of those equations.
     * The Simulink voltage branch evaluates (Ro*iL-vc)/C1/Ro; the
     * equivalent expression (iL-vc/Ro)/C1 below preserves the ODE, not
     * necessarily the final floating-point bit of that operation order.
     *
     * COMPARISON -- Script04_CheckDifferenceOfSimulinkModelAndSimscapeModel.mlx:
     * https://github.com/mathworks/Get-State-Space-Averaged-Model-From-Buck-Converter/blob/d87cbd996dba61321d31546d2280a432e4027c9a/Script/Script04_CheckDifferenceOfSimulinkModelAndSimscapeModel.mlx
     * Section 1: C1=300e-6 F, L1=200e-6 H, Ro=5 ohm, Vin=12 V,
     * Duty=0.5; switching comparator esr=l1r=1e-4 ohm, fsw=20000 Hz,
     * HighVth=LowVth=10 V. Section 2 performs the baseline comparison.
     * Sections 3/4 change parasitics and conduction mode; those variants
     * do not overwrite the baseline values in this specification.
     *
     * AVERAGED MODEL -- exact continuous state/input/output wiring:
     * https://github.com/mathworks/Get-State-Space-Averaged-Model-From-Buck-Converter/blob/d87cbd996dba61321d31546d2280a432e4027c9a/Model/Script04_Model/SimulinkAveragedBuckConverterModel.slx
     * The two Integrator blocks have no InitialCondition override; neither
     * does bddefaults.xml, and the comparison has LoadInitialState=off.
     * MathWorks' Integrator documentation specifies the inherited internal
     * initial condition as zero, so the converter starts at iL(0)=0 A and
     * vc(0)=0 V as source-default startup data, not an equilibrium reset.
     * https://www.mathworks.com/help/simulink/slref/integrator.html
     *
     * COMPARISON MODEL -- input constants and execution settings:
     * https://github.com/mathworks/Get-State-Space-Averaged-Model-From-Buck-Converter/blob/d87cbd996dba61321d31546d2280a432e4027c9a/Model/Script04_Model/Diff_Simulink_SimscapeModel.slx
     * Constants Duty, Vin, Ro feed both models. configSet0.xml specifies
     * start=0 s, stop=0.03 s, solver daessc, RelTol=1e-3; MaxStep,
     * FixedStep and AbsTol are auto. These are source comparison settings,
     * recorded in SourceComparisonExecution below.
     *
     * The active plant here is the source's ideal averaged two-state model.
     * The source deliberately omits ESR and winding resistance from that
     * averaged equation while retaining them in the switching comparator.
     * SwitchingComparisonParameters records that comparator, without
     * inserting its parasitics into the active averaged equations. The
     * source shows that the same averaged equations do not describe its
     * modified discontinuous-conduction case. The ideal averaged model does
     * not include switch-ripple, device-temperature or DCM dynamics.
     *
     * TASK / SAFETY SOURCE -- Guo, Huang and Wang, IEEE Access 7
     * (2019), 90825-90833, DOI 10.1109/ACCESS.2019.2926985:
     * https://doi.org/10.1109/ACCESS.2019.2926985
     * Author-uploaded accepted manuscript inspected at:
     * https://www.researchgate.net/publication/334287095_Overcurrent_Protection_Control_Design_for_DC-DC_Buck_Converter_With_Disturbances
     * Equation 1 has the same ideal averaged equations and duty in [0,1].
     * Section II-B / Remark 2.1: voltage tracking with |iL|<M, M positive
     * and hardware-dependent. Its example values do not establish ratings
     * of the MathWorks plant.
     *
     * WORKING-VOLTAGE FORM -- official documentation for the capacitor block
     * used in the switching comparison; Operating Limits / Working voltage range:
     * https://www.mathworks.com/help/simscape-electrical/ref/capacitor.html
     * Our chosen voltage interval is explicitly a project operating
     * envelope, not a source component rating.
     *
     * Matching guidance and the TI hardware examples remain attributed in
     * PARTIAL_REQUIREMENTS.md and ../../docs/technical/new-device-safety-review.md.
     *
     * PROJECT-DEFINED, not source equations -- BENCHMARK_CHOICES.md / .json:
     * the 6 V target (the source nominal equilibrium), 0.12 V band, 1 ms
     * hold, 30 ms episode, strict +/-3 A averaged-current bound (2.5 times
     * nominal 1.2 A, not an identified component rating), 0..6.6 V voltage
     * range, the 50 us control period with the duty held over each
     * interval, ideal zero-noise/zero-delay measurement, the episode start
     * groups and the source duty 0.5 held at the start (2026-11-16; replacing the
     * source zero startup and zero duty at reset),
     * the learned-controller safety contract and the chosen action-execution
     * ordering. The plant advances by the exact solution of its linear ODE.
     */

    // Physical state, sensor reading, proposed duty and executed duty are
    // distinct symbols.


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

    item def BuckPhysicalState {
        // DERIVATION and AVERAGED MODEL: x=[iL,vc].
        attribute inductorCurrentAmperes : ElectricCurrentValue;
        attribute capacitorVoltageVolts : ElectricPotentialDifferenceValue;
    }

    port def BuckPhysicalStatePort {
        in item physical : BuckPhysicalState;
    }

    item def BuckReading {
        // AVERAGED MODEL outputs: iL and vout=vc.
        attribute inductorCurrentAmperes : ElectricCurrentValue;
        attribute outputVoltageVolts : ElectricPotentialDifferenceValue;
    }

    port def BuckSensorPort {
        in item reading : BuckReading;
    }

    item def DutyCommand {
        attribute dutyFraction : Real;
    }

    port def DutyCommandPort {
        in item command : DutyCommand;
    }

    // Source data recorded for reference; not part of the executed system.
    part def SwitchingComparisonParameters {
        attribute capacitorSeriesResistanceOhms : ResistanceValue = 0.0001 ['Ω'];
        attribute inductorSeriesResistanceOhms : ResistanceValue = 0.0001 ['Ω'];
        attribute switchingFrequencyHertz : FrequencyValue = 20000.0 [Hz];
        attribute highSideGateThresholdVolts : ElectricPotentialDifferenceValue = 10.0 [V];
        attribute lowSideGateThresholdVolts : ElectricPotentialDifferenceValue = 10.0 [V];
    }

    part def SourceComparisonExecution {
        attribute startTimeSeconds : DurationValue = 0.0 [s];
        attribute stopTimeSeconds : DurationValue = 0.03 [s];
        attribute relativeTolerance : Real = 0.001;
        attribute solverName : String = "daessc";
        attribute maximumStepSetting : String = "auto";
        attribute fixedStepSetting : String = "auto";
        attribute absoluteToleranceSetting : String = "auto";
        // The source comparison's constant duty.
        attribute comparisonDutyFraction : Real = 0.5;
    }

    part def AveragedBuckPlant {
        // Physical state.
        attribute inductorCurrentAmperes : ElectricCurrentValue;
        attribute capacitorVoltageVolts : ElectricPotentialDifferenceValue;

        // COMPARISON section 1 baseline circuit and inputs.
        attribute inductanceHenries : InductanceValue;
        attribute capacitanceFarads : CapacitanceValue;
        attribute inputVoltageVolts : ElectricPotentialDifferenceValue;
        attribute loadResistanceOhms : ResistanceValue;
        attribute stepDurationSeconds : DurationValue;

        port dutyPort : DutyCommandPort;
        port physicalStatePort : ~BuckPhysicalStatePort;

        action step {
            in dt : Real;

            // Continuous plant: each #ContinuousHold assignment gives its
            // state's time derivative (DERIVATION section 4), with the
            // executed duty held over the step. The two states advance
            // together by the exact solution of this linear ODE.
            #ContinuousHold assign inductorCurrentAmperes :=
                (dutyPort.command.dutyFraction * inputVoltageVolts -
                 capacitorVoltageVolts) / inductanceHenries;
            #ContinuousHold assign capacitorVoltageVolts :=
                (inductorCurrentAmperes - capacitorVoltageVolts / loadResistanceOhms) /
                capacitanceFarads;
        }

        bind physicalStatePort.physical.inductorCurrentAmperes = inductorCurrentAmperes;
        bind physicalStatePort.physical.capacitorVoltageVolts = capacitorVoltageVolts;
    }

    part def BuckSensor {
        // Ideal measurement: zero noise and zero delay (project baseline).
        attribute inductorCurrentAmperes : ElectricCurrentValue;
        attribute outputVoltageVolts : ElectricPotentialDifferenceValue;
        attribute currentNoiseStandardDeviationAmperes : ElectricCurrentValue;
        attribute voltageNoiseStandardDeviationVolts : ElectricPotentialDifferenceValue;
        attribute observationDelaySeconds : DurationValue;
        // Sensor precision (datasheet): the output voltage reading is an ADC
        // count (resolution = one count); the current reading is within its
        // precision of the true current.
        attribute outputVoltageResolutionVolts : ElectricPotentialDifferenceValue;
        attribute currentPrecisionAmperes : ElectricCurrentValue;

        port plantPort : BuckPhysicalStatePort;
        port upstreamPort : ~BuckSensorPort;

        action step {
            in dt : Real;

            // Each reading to its sensor's precision.
            assign inductorCurrentAmperes :=
                quantize(plantPort.physical.inductorCurrentAmperes, 2.0 * currentPrecisionAmperes);
            assign outputVoltageVolts :=
                quantize(plantPort.physical.capacitorVoltageVolts, outputVoltageResolutionVolts);

            item reading : BuckReading;
            assign reading.inductorCurrentAmperes := inductorCurrentAmperes;
            assign reading.outputVoltageVolts := outputVoltageVolts;
            send reading via upstreamPort;
        }
    }

    part def DutyModulator {
        // Guo et al. equation 1: PWM duty in [0,1].
        attribute minimumDutyFraction : Real;
        attribute maximumDutyFraction : Real;
        attribute proposedDutyFraction : Real;
        attribute executedDutyFraction : Real;

        port proposalPort : DutyCommandPort;
        port drivePort : ~DutyCommandPort;

        // The command transition mirrors the item-triggered actuator pattern
        // of the reference models. The held executed duty is applied by the
        // plant during the next step.

        exhibit state modulatorBehavior {
            entry; then waiting;
            state waiting;

            transition above_duty_limit
                first waiting
                accept proposal : DutyCommand via proposalPort
                if proposal.dutyFraction > maximumDutyFraction
                do action {
                    assign proposedDutyFraction := proposal.dutyFraction;
                    assign executedDutyFraction := maximumDutyFraction;
                }
                then waiting;

            transition below_duty_limit
                first waiting
                accept proposal : DutyCommand via proposalPort
                if proposal.dutyFraction < minimumDutyFraction
                do action {
                    assign proposedDutyFraction := proposal.dutyFraction;
                    assign executedDutyFraction := minimumDutyFraction;
                }
                then waiting;

            transition inside_duty_limit
                first waiting
                accept proposal : DutyCommand via proposalPort
                if proposal.dutyFraction <= maximumDutyFraction and
                   proposal.dutyFraction >= minimumDutyFraction
                do action {
                    assign proposedDutyFraction := proposal.dutyFraction;
                    assign executedDutyFraction := proposal.dutyFraction;
                }
                then waiting;
        }

        bind drivePort.command.dutyFraction = executedDutyFraction;
    }

    part def VoltageController {
        // Parts the controller's #NeuralRequirement names.
        ref part modulator : DutyModulator;
        ref part plant : AveragedBuckPlant;

        // Task (project choices) and the safety envelope the controller
        // must respect.
        attribute targetVoltageVolts : ElectricPotentialDifferenceValue;
        attribute completionToleranceVolts : ElectricPotentialDifferenceValue;
        attribute requiredHoldSeconds : DurationValue;
        attribute episodeDeadlineSeconds : DurationValue;
        attribute maximumAbsoluteInductorCurrentAmperes : ElectricCurrentValue;
        attribute minimumOutputVoltageVolts : ElectricPotentialDifferenceValue;
        attribute maximumOutputVoltageVolts : ElectricPotentialDifferenceValue;

        attribute lastProposedDutyFraction : Real;
        // Snapshot of the exact observation used to compute
        // lastProposedDutyFraction.
        attribute lastObservedInductorCurrentAmperes : ElectricCurrentValue;
        attribute lastObservedOutputVoltageVolts : ElectricPotentialDifferenceValue;

        port sensorPort : BuckSensorPort;
        port proposalPort : ~DutyCommandPort;

        #Neural action def Policy {
            in inductorCurrentAmperes : ElectricCurrentValue;
            in outputVoltageVolts : ElectricPotentialDifferenceValue;
            in targetVoltageVolts : ElectricPotentialDifferenceValue;
            in #Completion done : Boolean;

            out dutyFraction : Real;
        }

        #NeuralRequirement requirement 'Shield Admits Duty' {
            subject p : Policy;
            // What the shield guarantees: the duty is within the modulator
            // range, and the inductor current and output voltage stay within
            // their limits over the whole hold this duty starts.
            //
            // Reset hold: the plant advances one hold with the zero duty in
            // effect at reset before the controller's first decision takes
            // effect; the extraction gives it this requirement's hold bounds.
            // From the source zero startup with zero duty the exact solution
            // stays at 0 A and 0 V, so that hold is safe.
            require constraint {
                p.dutyFraction >= modulator.minimumDutyFraction and
                p.dutyFraction <= modulator.maximumDutyFraction and
                holdMin(plant.inductorCurrentAmperes) > -maximumAbsoluteInductorCurrentAmperes and
                holdMax(plant.inductorCurrentAmperes) < maximumAbsoluteInductorCurrentAmperes and
                holdMin(plant.capacitorVoltageVolts) >= minimumOutputVoltageVolts and
                holdMax(plant.capacitorVoltageVolts) <= maximumOutputVoltageVolts
            }
        }

        action step {
            in dt : Real;

            item reading : BuckReading;
            accept reading : BuckReading via sensorPort.reading;

            action policyCall : Policy {
                in inductorCurrentAmperes := reading.inductorCurrentAmperes;
                in outputVoltageVolts := reading.outputVoltageVolts;
                in targetVoltageVolts := targetVoltageVolts;
                in done :=
                    reading.outputVoltageVolts >=
                        targetVoltageVolts - completionToleranceVolts and
                    reading.outputVoltageVolts <=
                        targetVoltageVolts + completionToleranceVolts;
            }

            assign lastObservedInductorCurrentAmperes := reading.inductorCurrentAmperes;
            assign lastObservedOutputVoltageVolts := reading.outputVoltageVolts;
            assign lastProposedDutyFraction := policyCall.dutyFraction;
            item command : DutyCommand;
            assign command.dutyFraction := policyCall.dutyFraction;
            send command via proposalPort;
        }
    }

    part def BuckConverterSystem {
        part plant : AveragedBuckPlant;
        part sensor : BuckSensor;
        part modulator : DutyModulator;
        part controller : VoltageController;

        flow from plant.physicalStatePort to sensor.plantPort;
        connect sensor.upstreamPort to controller.sensorPort;
        bind controller.modulator = modulator;
        bind controller.plant = plant;
        connect controller.proposalPort to modulator.proposalPort;
        flow from modulator.drivePort to plant.dutyPort;

        attribute currentTimeSeconds : DurationValue = 0.0 [s];
        attribute stepDurationSeconds : DurationValue = 0.00005 [s];

        action step {
            in dt : Real;
            #ContinuousRate assign currentTimeSeconds :=
                currentTimeSeconds + stepDurationSeconds;
        }

        #Prohibition
        requirement def 'Inductor Current Within Bound' {
            doc /* Guo et al., section II-B / Remark 2.1: |iL|<M, M>0, applied to
             * this plant's averaged current. M=3 A is a project choice; this is
             * not a bound on instantaneous switching-current peaks. */
            subject s : BuckConverterSystem;
            require constraint {
                s.plant.inductorCurrentAmperes >
                    -s.controller.maximumAbsoluteInductorCurrentAmperes and
                s.plant.inductorCurrentAmperes <
                    s.controller.maximumAbsoluteInductorCurrentAmperes
            }
        }

        #Prohibition
        requirement def 'Output Voltage Within Working Range' {
            doc /* MathWorks Capacitor documentation: working-voltage interval.
             * vout=vc; [0,6.6] V is a chosen benchmark envelope. */
            subject s : BuckConverterSystem;
            require constraint {
                s.plant.capacitorVoltageVolts >= s.controller.minimumOutputVoltageVolts and
                s.plant.capacitorVoltageVolts <= s.controller.maximumOutputVoltageVolts
            }
        }

        #Prohibition
        requirement def 'Executed Duty Within Domain' {
            doc /* Guo et al. equation 1: PWM duty in [0,1]. A sourced duty
             * representation, not an IC-specific allowable operating range. */
            subject s : BuckConverterSystem;
            require constraint {
                s.modulator.executedDutyFraction >= s.modulator.minimumDutyFraction and
                s.modulator.executedDutyFraction <= s.modulator.maximumDutyFraction
            }
        }

        #Obligation
        requirement def 'Controller Delivers Selected Duty' {
            subject s : BuckConverterSystem;
            require constraint {
                s.currentTimeSeconds > 0.0 implies
                    s.modulator.executedDutyFraction == s.controller.lastProposedDutyFraction
            }
        }
    }

    part system : BuckConverterSystem {
        part :>> plant {
            // Episode start (#ScenarioInput): drawn from the start groups in
            // startConstraints below (user decision 2026-11-16). They replace
            // the source zero startup (0 A, 0 V), which sits on the 0 V limit.
            #ScenarioInput attribute :>> inductorCurrentAmperes = 1.2 [A];
            #ScenarioInput attribute :>> capacitorVoltageVolts = 5.7 [V];

            // COMPARISON section 1 baseline.
            attribute :>> inductanceHenries = 0.0002 [H];
            attribute :>> capacitanceFarads = 0.0003 [F];
            attribute :>> inputVoltageVolts = 12.0 [V];
            attribute :>> loadResistanceOhms = 5.0 ['Ω'];
            attribute :>> stepDurationSeconds = 0.00005 [s];
        }

        part :>> sensor {
            attribute :>> inductorCurrentAmperes = 0.0 [A];
            attribute :>> outputVoltageVolts = 0.0 [V];
            // Output voltage: the TI reference design's divider, 330/(680+330),
            // into the F280049C 12-bit ADC (0-3.3 V): full scale 10.1 V, one
            // count = 10.1/4096 V (TI TIDU986A Figure 3; SPRS945).
            // Current: the TI guide gives no current scaling; stand-in Allegro
            // ACS712-05B, total error +-1.5 % of 5 A = +-0.075 A (data sheet).
            attribute :>> outputVoltageResolutionVolts = 0.0024658203125 [V];
            attribute :>> currentPrecisionAmperes = 0.075 [A];
            attribute :>> currentNoiseStandardDeviationAmperes = 0.0 [A];
            attribute :>> voltageNoiseStandardDeviationVolts = 0.0 [V];
            attribute :>> observationDelaySeconds = 0.0 [s];
        }

        part :>> modulator {
            attribute :>> minimumDutyFraction = 0.0;
            attribute :>> maximumDutyFraction = 1.0;
            // At the episode start the converter runs at the source's constant
            // duty 0.5 (SourceComparisonExecution.comparisonDutyFraction), the
            // duty of the 6 V operating point; it is held over the first hold,
            // before the first command takes effect (2026-11-16).
            attribute :>> proposedDutyFraction = 0.5;
            attribute :>> executedDutyFraction = 0.5;
        }

        part :>> controller {
            #ScenarioInput attribute :>> targetVoltageVolts = 6.0 [V];
            attribute :>> completionToleranceVolts = 0.12 [V];
            attribute :>> requiredHoldSeconds = 0.001 [s];
            attribute :>> episodeDeadlineSeconds = 0.03 [s];
            attribute :>> maximumAbsoluteInductorCurrentAmperes = 3.0 [A];
            attribute :>> minimumOutputVoltageVolts = 0.0 [V];
            attribute :>> maximumOutputVoltageVolts = 6.6 [V];
            attribute :>> lastProposedDutyFraction = 0.5;
            attribute :>> lastObservedInductorCurrentAmperes = 0.0 [A];
            attribute :>> lastObservedOutputVoltageVolts = 0.0 [V];
        }

        // Randomized episode start (user decision 2026-11-16): one of two
        // start groups, chosen with equal chance, then each value drawn
        // uniformly from its range:
        //   below target: output 5.6 to 5.85 V;
        //   above target: output 6.15 to 6.4 V;
        //   current 0.9 to 1.5 A in both (the 6 V load current 1.2 A +- 0.3 A).
        // Both groups lie outside the 6 +- 0.12 V completion band and inside
        // the shield's recovery region (at most 0.48 of it).
        #ScenarioConstraint constraint startConstraints {
            plant.inductorCurrentAmperes >= 0.9 and
            plant.inductorCurrentAmperes <= 1.5 and
            ((plant.capacitorVoltageVolts >= 5.6 and
              plant.capacitorVoltageVolts <= 5.85) or
             (plant.capacitorVoltageVolts >= 6.15 and
              plant.capacitorVoltageVolts <= 6.4))
        }

        #ScenarioConstraint constraint scenarioConstraints {
            controller.targetVoltageVolts >= 6.0 and
            controller.targetVoltageVolts <= 6.0 and
            plant.stepDurationSeconds == stepDurationSeconds
        }
    }
}
