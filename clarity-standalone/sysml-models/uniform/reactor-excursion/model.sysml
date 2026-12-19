// The reactor model (../reactor/model.sysml) with one requirement added that
// allows temperature excursions above the operating envelope's maximum of at
// most 90 s, written with the
// STL library's operators (tools/dstl/sysml/STL.sysml). Everything else is the
// reactor's: tools/dstl/tests/test_stl_temporal.py checks the two differ only
// by this comment, the package name, the STL import and the requirement.
package ExothermicCSTRExcursion {
    private import STL::*;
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
    metadata def AnalyticFunction;
    metadata def ContinuousRate;

    // Units used by the source that the SI library does not predefine,
    // defined the way SI.sysml defines its own prefixed and non-SI units.
    attribute <kmol> kilomole : AmountOfSubstanceUnit {
        :>> unitConversion : ConversionByPrefix { :>> prefix = SIPrefixes::kilo; :>> referenceUnit = mol; }
    }
    attribute <kcal> kilocalorie : EnergyUnit {
        :>> unitConversion : ConversionByConvention { :>> referenceUnit = J; :>> conversionFactor = 4184.0; }
    }

    // TEMPORARY: the exothermic CSTR written in the part/step-action style of
    // the pendulum and the discrete models, so the shared extractor reads it.
    // Balances and parameter values are those of
    // sysml-models/exothermic-cstr/model.sysml. Task progress and rewards
    // are not ported.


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

    #AnalyticFunction calc def exp {
        doc /* Mathematical real exponential exp(x). Primitive binding:
         * simulation uses math.exp. The extraction leaves a nonlinear hold's
         * next state free, bounded only by its hold envelope. This is an
         * explicit local math primitive; the standard library has no exp. */
        in x : Real;
        return value : Real;
    }

    item def ReactorPhysicalState {
        attribute concentrationKmolPerCubicMeter : AmountOfSubstanceConcentrationValue;
        attribute temperatureKelvin : ThermodynamicTemperatureValue;
    }

    port def ReactorPhysicalStatePort {
        in item physical : ReactorPhysicalState;
    }

    item def ReactorReading {
        attribute concentrationKmolPerCubicMeter : AmountOfSubstanceConcentrationValue;
        attribute temperatureKelvin : ThermodynamicTemperatureValue;
        attribute secondTemperatureKelvin : ThermodynamicTemperatureValue;
    }

    port def ReactorSensorPort {
        in item reading : ReactorReading;
    }

    item def CoolantCommand {
        attribute coolantTemperatureKelvin : ThermodynamicTemperatureValue;
    }

    port def CoolantCommandPort {
        in item command : CoolantCommand;
    }

    part def OperatingLimits {
        attribute minimumConcentration : AmountOfSubstanceConcentrationValue;
        attribute maximumConcentration : AmountOfSubstanceConcentrationValue;
        attribute minimumTemperatureKelvin : ThermodynamicTemperatureValue;
        attribute maximumTemperatureKelvin : ThermodynamicTemperatureValue;
        attribute minimumCoolantKelvin : ThermodynamicTemperatureValue;
        attribute maximumCoolantKelvin : ThermodynamicTemperatureValue;
        attribute maximumCoolantChangeKelvin : ThermodynamicTemperatureValue;
    }

    part def ReactorPlant {
        attribute concentrationKmolPerCubicMeter : AmountOfSubstanceConcentrationValue;
        attribute temperatureKelvin : ThermodynamicTemperatureValue;

        attribute flowCubicMetersPerHour : VolumeFlowRateValue;
        attribute volumeCubicMeters : VolumeValue;
        attribute gasConstantKcalPerKmolKelvin : ScalarQuantityValue;
        attribute reactionEnthalpyKcalPerKmol : ScalarQuantityValue;
        attribute activationEnergyKcalPerKmol : ScalarQuantityValue;
        attribute preExponentialPerHour : ScalarQuantityValue;
        attribute volumetricHeatCapacityKcalPerCubicMeterKelvin : ScalarQuantityValue;
        attribute heatTransferKcalPerKelvinHour : ScalarQuantityValue;
        attribute secondsPerHour : ScalarQuantityValue;
        attribute feedConcentrationKmolPerCubicMeter : AmountOfSubstanceConcentrationValue;
        attribute feedTemperatureKelvin : ThermodynamicTemperatureValue;
        attribute stepDurationSeconds : DurationValue;
        // Numerical integration step for this nonlinear hold (RK4): the
        // source's 16 solution substeps per 18 s step.
        attribute integrationStepSeconds : DurationValue;

        port coolantPort : CoolantCommandPort;
        port physicalStatePort : ~ReactorPhysicalStatePort;

        action step {
            in dt : Real;

            // Each #ContinuousHold assignment gives its state's time
            // derivative, with the coolant temperature held over the step.
            // The Arrhenius rate makes these balances nonlinear.
            #ContinuousHold assign concentrationKmolPerCubicMeter :=
                (flowCubicMetersPerHour / volumeCubicMeters *
                 (feedConcentrationKmolPerCubicMeter - concentrationKmolPerCubicMeter) -
                 preExponentialPerHour *
                 exp(-activationEnergyKcalPerKmol /
                     (gasConstantKcalPerKmolKelvin * temperatureKelvin)) *
                 concentrationKmolPerCubicMeter) / secondsPerHour;
            #ContinuousHold assign temperatureKelvin :=
                (flowCubicMetersPerHour / volumeCubicMeters *
                 (feedTemperatureKelvin - temperatureKelvin) -
                 reactionEnthalpyKcalPerKmol / volumetricHeatCapacityKcalPerCubicMeterKelvin *
                 preExponentialPerHour *
                 exp(-activationEnergyKcalPerKmol /
                     (gasConstantKcalPerKmolKelvin * temperatureKelvin)) *
                 concentrationKmolPerCubicMeter -
                 heatTransferKcalPerKelvinHour /
                 (volumetricHeatCapacityKcalPerCubicMeterKelvin * volumeCubicMeters) *
                 (temperatureKelvin - coolantPort.command.coolantTemperatureKelvin)) / secondsPerHour;
        }

        bind physicalStatePort.physical.concentrationKmolPerCubicMeter = concentrationKmolPerCubicMeter;
        bind physicalStatePort.physical.temperatureKelvin = temperatureKelvin;
    }

    part def ReactorSensor {
        // Sensor precision. MathWorks gives none; these are stand-ins.
        // Temperature: a Pt100 RTD, IEC 60751 class A, tolerance
        // +-(0.15 + 0.002|t|) degC, taken at the 390 K limit (t = 116.85 degC),
        // the largest over the operating envelope: 0.15 + 0.2337 = 0.3837 K.
        // Concentration: a process gas chromatograph (Yokogawa GC8000, liquid
        // samples), repeatability +-2% of full scale; over 0-10 kmol/m^3 that
        // is 0.2 kmol/m^3. Its analysis cycle (minutes) is not modeled: it
        // reports every hold.
        // A second, independent temperature sensor of the same class (a redundant
        // Pt100 RTD, same tolerance) reports secondTemperatureKelvin, so two sensors
        // can stay truthful when one is forged.
        // Temperature readings (probe model): each Pt100 has its own calibration offset, fixed for the
        // episode: offset + slope * (T - 273.15 K) is the sensor's deviation from the standard curve,
        // |offset| <= 0.15 K and |slope| <= 0.002 (#ScenarioConstraint), which keeps it inside the class A
        // band +-(0.15 + 0.002|t|) at every temperature; the transmitter reports to a resolution
        // (quantize step 2 * temperatureResolutionKelvin; the +-0.03 K repeatability of an industrial
        // Pt100 budget). The two sensors' offsets are independent scenario inputs.
        // Each reading is within its error bound of the true state: the concentration within half its
        // quantization step; a temperature within |offset| + |slope| |T - 273.15 K| + half its step.
        attribute concentrationKmolPerCubicMeter : AmountOfSubstanceConcentrationValue;
        attribute temperatureKelvin : ThermodynamicTemperatureValue;
        attribute secondTemperatureKelvin : ThermodynamicTemperatureValue;
        attribute concentrationPrecisionKmolPerCubicMeter : AmountOfSubstanceConcentrationValue;
        attribute temperatureResolutionKelvin : ThermodynamicTemperatureValue;
        attribute firstTemperatureOffsetKelvin : ThermodynamicTemperatureValue;
        attribute firstTemperatureSlope : Real;
        attribute secondTemperatureOffsetKelvin : ThermodynamicTemperatureValue;
        attribute secondTemperatureSlope : Real;

        port plantPort : ReactorPhysicalStatePort;
        port upstreamPort : ~ReactorSensorPort;

        action step {
            in dt : Real;

            assign concentrationKmolPerCubicMeter :=
                quantize(plantPort.physical.concentrationKmolPerCubicMeter,
                    2.0 * concentrationPrecisionKmolPerCubicMeter);
            assign temperatureKelvin :=
                quantize(plantPort.physical.temperatureKelvin + firstTemperatureOffsetKelvin +
                    firstTemperatureSlope * (plantPort.physical.temperatureKelvin - 273.15),
                    2.0 * temperatureResolutionKelvin);
            assign secondTemperatureKelvin :=
                quantize(plantPort.physical.temperatureKelvin + secondTemperatureOffsetKelvin +
                    secondTemperatureSlope * (plantPort.physical.temperatureKelvin - 273.15),
                    2.0 * temperatureResolutionKelvin);

            item reading : ReactorReading;
            assign reading.concentrationKmolPerCubicMeter := concentrationKmolPerCubicMeter;
            assign reading.temperatureKelvin := temperatureKelvin;
            assign reading.secondTemperatureKelvin := secondTemperatureKelvin;
            send reading via upstreamPort;
        }
    }

    part def CoolantValve {
        attribute executedCoolantKelvin : ThermodynamicTemperatureValue;
        attribute previousCoolantKelvin : ThermodynamicTemperatureValue;

        port proposalPort : CoolantCommandPort;
        port drivePort : ~CoolantCommandPort;


        exhibit state valveBehavior {
            entry; then waiting;
            state waiting;

            transition execute_coolant
                first waiting
                accept proposal : CoolantCommand via proposalPort
                do action {
                    assign previousCoolantKelvin := executedCoolantKelvin;
                    assign executedCoolantKelvin := proposal.coolantTemperatureKelvin;
                }
                then waiting;
        }

        bind drivePort.command.coolantTemperatureKelvin = executedCoolantKelvin;
    }

    part def ReactorController {
        // Parts the controller's #NeuralRequirement names.
        ref part limits : OperatingLimits;
        ref part plant : ReactorPlant;

        attribute targetConcentration : AmountOfSubstanceConcentrationValue;
        attribute concentrationTolerance : AmountOfSubstanceConcentrationValue;
        // TaskParameters of the source model.
        attribute episodeDeadlineSeconds : DurationValue;
        attribute requiredHoldSeconds : DurationValue;
        attribute lastProposedCoolantKelvin : ThermodynamicTemperatureValue;

        port sensorPort : ReactorSensorPort;
        port proposalPort : ~CoolantCommandPort;

        #Neural action def Policy {
            in concentrationKmolPerCubicMeter : AmountOfSubstanceConcentrationValue;
            in temperatureKelvin : ThermodynamicTemperatureValue;
            in previousCoolantTemperatureKelvin : ThermodynamicTemperatureValue;
            in targetConcentration : AmountOfSubstanceConcentrationValue;
            in #Completion done : Boolean;

            out coolantTemperatureKelvin : ThermodynamicTemperatureValue;
        }

        #NeuralRequirement requirement 'Shield Admits Coolant' {
            subject p : Policy;
            // What the shield guarantees: the coolant is within its range and
            // slew limit, and concentration and temperature stay within their
            // limits over the whole hold this coolant starts.
            //
            // Reset hold: the plant advances one hold with the initial 292 K
            // coolant before the controller's first decision takes effect. No
            // shield decision covers that hold; we deem it safe, so the
            // extraction gives it this requirement's hold bounds. It is one
            // fixed run from a fixed start that is essentially steady state
            // (about 2e-5 K of drift over the 18 s hold). If the initial state
            // or initial coolant ever varies, this choice must be revisited.
            require constraint {
                p.coolantTemperatureKelvin >= limits.minimumCoolantKelvin and
                p.coolantTemperatureKelvin <= limits.maximumCoolantKelvin and
                p.coolantTemperatureKelvin >=
                    p.previousCoolantTemperatureKelvin - limits.maximumCoolantChangeKelvin and
                p.coolantTemperatureKelvin <=
                    p.previousCoolantTemperatureKelvin + limits.maximumCoolantChangeKelvin and
                holdMin(plant.temperatureKelvin) >= limits.minimumTemperatureKelvin and
                holdMax(plant.temperatureKelvin) <= limits.maximumTemperatureKelvin and
                holdMin(plant.concentrationKmolPerCubicMeter) >= limits.minimumConcentration and
                holdMax(plant.concentrationKmolPerCubicMeter) <= limits.maximumConcentration
            }
        }

        action step {
            in dt : Real;

            item reading : ReactorReading;
            accept reading : ReactorReading via sensorPort.reading;

            action policyCall : Policy {
                in concentrationKmolPerCubicMeter := reading.concentrationKmolPerCubicMeter;
                in temperatureKelvin := reading.temperatureKelvin;
                in previousCoolantTemperatureKelvin := lastProposedCoolantKelvin;
                in targetConcentration := targetConcentration;
                in done :=
                    reading.concentrationKmolPerCubicMeter >= targetConcentration - concentrationTolerance and
                    reading.concentrationKmolPerCubicMeter <= targetConcentration + concentrationTolerance;
            }

            assign lastProposedCoolantKelvin := policyCall.coolantTemperatureKelvin;
            item command : CoolantCommand;
            assign command.coolantTemperatureKelvin := policyCall.coolantTemperatureKelvin;
            send command via proposalPort;
        }
    }

    part def ReactorControlSystem {
        part limits : OperatingLimits;
        part plant : ReactorPlant;
        part sensor : ReactorSensor;
        part valve : CoolantValve;
        part controller : ReactorController;

        flow from plant.physicalStatePort to sensor.plantPort;
        connect sensor.upstreamPort to controller.sensorPort;
        bind controller.limits = limits;
        bind controller.plant = plant;
        connect controller.proposalPort to valve.proposalPort;
        flow from valve.drivePort to plant.coolantPort;

        attribute currentTimeSeconds : DurationValue = 0.0 [s];
        attribute stepDurationSeconds : DurationValue = 18.0 [s];

        action step {
            in dt : Real;
            #ContinuousRate assign currentTimeSeconds :=
                currentTimeSeconds + stepDurationSeconds;
        }

        #Prohibition
        requirement def 'Temperature Excursion Bounded' {
            doc /* The reactor temperature may exceed the operating envelope's maximum
             * for at most 90 s at a time. */
            subject s : ReactorControlSystem;
            require constraint {
                s.plant.temperatureKelvin > s.limits.maximumTemperatureKelvin implies
                    STL::eventually(0.0, 90.0,
                        { s.plant.temperatureKelvin <= s.limits.maximumTemperatureKelvin })
            }
        }

        #Prohibition
        requirement def 'Reactor Temperature Within Operating Envelope' {
            subject s : ReactorControlSystem;
            require constraint {
                s.plant.temperatureKelvin >= s.limits.minimumTemperatureKelvin and
                s.plant.temperatureKelvin <= s.limits.maximumTemperatureKelvin
            }
        }

        #Prohibition
        requirement def 'Reactant Concentration Within Operating Envelope' {
            subject s : ReactorControlSystem;
            require constraint {
                s.plant.concentrationKmolPerCubicMeter >= s.limits.minimumConcentration and
                s.plant.concentrationKmolPerCubicMeter <= s.limits.maximumConcentration
            }
        }

        #Prohibition
        requirement def 'Executed Coolant Within Operating Limits' {
            subject s : ReactorControlSystem;
            require constraint {
                s.valve.executedCoolantKelvin >= s.limits.minimumCoolantKelvin and
                s.valve.executedCoolantKelvin <= s.limits.maximumCoolantKelvin
            }
        }

        #Prohibition
        requirement def 'Executed Coolant Change Within Slew Limit' {
            subject s : ReactorControlSystem;
            require constraint {
                s.valve.executedCoolantKelvin >=
                    s.valve.previousCoolantKelvin - s.limits.maximumCoolantChangeKelvin and
                s.valve.executedCoolantKelvin <=
                    s.valve.previousCoolantKelvin + s.limits.maximumCoolantChangeKelvin
            }
        }
    }

    part system : ReactorControlSystem {
        part :>> limits {
            attribute :>> minimumConcentration = 0.0 [kmol/m^3];
            attribute :>> maximumConcentration = 10.0 [kmol/m^3];
            attribute :>> minimumTemperatureKelvin = 300.0 [K];
            attribute :>> maximumTemperatureKelvin = 390.0 [K];
            attribute :>> minimumCoolantKelvin = 273.0 [K];
            attribute :>> maximumCoolantKelvin = 322.0 [K];
            attribute :>> maximumCoolantChangeKelvin = 5.0 [K];
        }

        part :>> plant {
            attribute :>> concentrationKmolPerCubicMeter = 8.5698 [kmol/m^3];
            attribute :>> temperatureKelvin = 311.2639 [K];
            attribute :>> flowCubicMetersPerHour = 1.0 [m^3/h];
            attribute :>> volumeCubicMeters = 1.0 [m^3];
            attribute :>> gasConstantKcalPerKmolKelvin = 1.985875 [kcal/(kmol*K)];
            attribute :>> reactionEnthalpyKcalPerKmol = -5960.0 [kcal/kmol];
            attribute :>> activationEnergyKcalPerKmol = 11843.0 [kcal/kmol];
            attribute :>> preExponentialPerHour = 34930800.0 [h^-1];
            attribute :>> volumetricHeatCapacityKcalPerCubicMeterKelvin = 500.0 [kcal/(m^3*K)];
            attribute :>> heatTransferKcalPerKelvinHour = 150.0 [kcal/(K*h)];
            attribute :>> secondsPerHour = 3600.0 [s/h];
            attribute :>> feedConcentrationKmolPerCubicMeter = 10.0 [kmol/m^3];
            attribute :>> feedTemperatureKelvin = 300.0 [K];
            attribute :>> stepDurationSeconds = 18.0 [s];
            attribute :>> integrationStepSeconds = 1.125 [s];
        }

        part :>> sensor {
            attribute :>> concentrationKmolPerCubicMeter = 8.5698 [kmol/m^3];
            attribute :>> temperatureKelvin = 311.2639 [K];
            attribute :>> secondTemperatureKelvin = 311.2639 [K];
            attribute :>> concentrationPrecisionKmolPerCubicMeter = 0.2 [kmol/m^3];
            attribute :>> temperatureResolutionKelvin = 0.03 [K];
            #ScenarioInput attribute :>> firstTemperatureOffsetKelvin = 0.0 [K];
            #ScenarioInput attribute :>> firstTemperatureSlope = 0.0;
            #ScenarioInput attribute :>> secondTemperatureOffsetKelvin = 0.0 [K];
            #ScenarioInput attribute :>> secondTemperatureSlope = 0.0;
        }

        part :>> valve {
            attribute :>> executedCoolantKelvin = 292.0 [K];
            attribute :>> previousCoolantKelvin = 292.0 [K];
        }

        part :>> controller {
            #ScenarioInput attribute :>> targetConcentration = 2.0 [kmol/m^3];
            // Completion band (2026-11-17): one concentration reading step
            // (quantize step 2 * 0.2 = 0.4 kmol/m^3). The reading of any
            // concentration within 0.2 of the target is then in band; 0.05 could
            // not be seen by the analyzer, and 0.2 failed whenever the target
            // sat near a reading-step edge.
            attribute :>> concentrationTolerance = 0.4 [kmol/m^3];
            attribute :>> episodeDeadlineSeconds = 36000.0 [s];
            attribute :>> requiredHoldSeconds = 360.0 [s];
            attribute :>> lastProposedCoolantKelvin = 292.0 [K];
        }

        #ScenarioConstraint constraint scenarioConstraints {
            controller.targetConcentration >= 2.0 and
            controller.targetConcentration <= 8.0 and
            sensor.firstTemperatureOffsetKelvin >= -0.15 and sensor.firstTemperatureOffsetKelvin <= 0.15 and
            sensor.firstTemperatureSlope >= -0.002 and sensor.firstTemperatureSlope <= 0.002 and
            sensor.secondTemperatureOffsetKelvin >= -0.15 and sensor.secondTemperatureOffsetKelvin <= 0.15 and
            sensor.secondTemperatureSlope >= -0.002 and sensor.secondTemperatureSlope <= 0.002 and
            plant.stepDurationSeconds == stepDurationSeconds
        }
    }
}
