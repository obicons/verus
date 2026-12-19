// SWaT: the Secure Water Treatment testbed (iTrust, SUTD), stages P1-P6, all 51 tags of the
// 2015 dataset. A simulation-only model: it is run by the CLARITY simulator
// (sysml-models/simulator.py) and is not a pipeline model (no #Neural controller, no nuXmv
// extraction, no design file). The six PLCs are written out as explicit scan code.
//
// Requirements: three #Prohibition safety limits, and per stage #Obligation requirements in
// STL (tools/dstl/sysml/STL.sysml) on the observable tags, describing the stage's intended
// behavior. Their thresholds and deadlines are literals, independent of the PLC parameters
// that implement them; validate the model together with STL.sysml.
//
// Sources: Mathur & Tippenhauer, "SWaT: a water treatment testbed for research and training on
// ICS security", CySWater 2016 (architecture, stages, 30-minute UF backwash); the 2015 SWaT
// dataset (data/SWaT/normal.csv), from which every threshold, timing, flow, gain and analyzer
// level below is estimated unless its comment says otherwise. README.md beside this file gives
// the estimate behind each value and the values that are assumptions.
//
// Conventions:
//   - Part instances are named by their SWaT tag (P101, MV101, LIT101, ...); a tag's value is
//     the instance's `status` (actuators) or `value` (instruments).
//   - Actuator status uses the dataset's encoding: pumps and the UV unit 1 = stopped,
//     2 = running; motorized valves 0 = travelling, 1 = closed, 2 = open.
//   - Units: level mm, flow m3/h, pressure kPa, conductivity uS/cm, ORP mV, pH, time s.
//   - One step is one scan: PLCs read the instruments of the previous step, actuators
//     respond, the process computes instrument targets, instruments settle, tanks integrate.
//     The part order in SWaTSystem is this execution order.
package SWaT {
    private import ScalarValues::*;
    private import STL::*;

    metadata def ContinuousRate;
    metadata def ScenarioInput;
    metadata def Prohibition;
    metadata def Obligation;

    // =========================================================================================
    // Field devices
    // =========================================================================================

    part def Pump {
        doc /* A fixed-speed pump. It runs while commanded and not faulted. */
        attribute cmdRun : Boolean;
        attribute faulted : Boolean;
        attribute status : Integer;

        action step {
            in dt : Real;
            if cmdRun and not faulted {
                assign status := 2;
            } else {
                assign status := 1;
            }
        }
    }

    part def UvDechlorinator {
        doc /* The UV dechlorinator UV401: on while commanded and not faulted. */
        attribute cmdOn : Boolean;
        attribute faulted : Boolean;
        attribute status : Integer;

        action step {
            in dt : Real;
            if cmdOn and not faulted {
                assign status := 2;
            } else {
                assign status := 1;
            }
        }
    }

    part def MotorizedValve {
        doc /* An on/off motorized valve. After a command to move it reports 0 (travelling) for
             * travelSeconds, then 2 (open) or 1 (closed). */
        attribute cmdOpen : Boolean;
        attribute status : Integer;
        attribute travelSeconds : Real;
        attribute travelElapsed : Real;

        action step {
            in dt : Real;
            if cmdOpen and not (status == 2) {
                assign status := 0;
                assign travelElapsed := travelElapsed + dt;
                if travelElapsed >= travelSeconds {
                    assign status := 2;
                    assign travelElapsed := 0.0;
                }
            }
            if not cmdOpen and not (status == 1) {
                assign status := 0;
                assign travelElapsed := travelElapsed + dt;
                if travelElapsed >= travelSeconds {
                    assign status := 1;
                    assign travelElapsed := 0.0;
                }
            }
        }
    }

    part def Tank {
        doc /* A storage tank. Its level changes at gain mm/s per m3/h of net flow; the stage's
             * process part sets the in- and outflow each step. */
        attribute levelMm : Real;
        attribute inflowM3h : Real;
        attribute outflowM3h : Real;
        attribute inflowGain : Real;
        attribute outflowGain : Real;

        action step {
            in dt : Real;
            #ContinuousRate assign levelMm :=
                levelMm + (inflowGain * inflowM3h - outflowGain * outflowM3h) * dt;
        }
    }

    part def LevelTransmitter {
        doc /* A tank level transmitter (LIT): reports the tank level. */
        ref tank : Tank;
        attribute value : Real;

        action step {
            in dt : Real;
            assign value := tank.levelMm;
        }
    }

    part def AnalogInstrument {
        doc /* A flow (FIT), pressure (PIT, DPIT) or analyzer (AIT) transmitter. Its reading
             * settles to the target the stage's process part sets, as a first-order lag with
             * time constant tauSeconds (implicit Euler, stable for every step). */
        attribute target : Real;
        attribute value : Real;
        attribute tauSeconds : Real;

        action step {
            in dt : Real;
            #ContinuousRate assign value := value + (target - value) * dt / (tauSeconds + dt);
        }
    }

    part def RawWaterSource {
        doc /* The raw water entering stage P1 and the RO feed's hardness: exogenous water
             * quality, constant over a run (the dataset shows them drifting over days). */
        attribute conductivity : Real;
        attribute ph : Real;
        attribute orp : Real;
        attribute roFeedHardness : Real;
    }

    // =========================================================================================
    // PLCs: one per stage. Each reads tags (possibly of other stages, over the plant network)
    // and writes its actuators' commands. Duty pumps run unless faulted; the standby pump of a
    // pair runs in its place when the duty pump is faulted (assumed switchover, not observed).
    // =========================================================================================

    part def Plc1 {
        doc /* Stage P1, raw water. MV101 keeps T101 between its L and H levels; the transfer
             * pump P101 (standby P102) fills T301 between its L and H levels, and stops when
             * T101 is at its LL level. */
        ref LIT101 : LevelTransmitter;
        ref LIT301 : LevelTransmitter;
        ref MV101 : MotorizedValve;
        ref P101 : Pump;
        ref P102 : Pump;
        attribute lit101High : Real;
        attribute lit101Low : Real;
        attribute lit101LowLow : Real;
        attribute lit301High : Real;
        attribute lit301Low : Real;
        attribute transferDemand : Boolean;

        action step {
            in dt : Real;
            if LIT101.value >= lit101High {
                assign MV101.cmdOpen := false;
            }
            if LIT101.value <= lit101Low {
                assign MV101.cmdOpen := true;
            }
            if LIT301.value <= lit301Low {
                assign transferDemand := true;
            }
            if LIT301.value >= lit301High {
                assign transferDemand := false;
            }
            attribute transfer : Boolean = transferDemand and LIT101.value > lit101LowLow;
            assign P101.cmdRun := transfer and not P101.faulted;
            assign P102.cmdRun := transfer and P101.faulted;
        }
    }

    part def Plc2 {
        doc /* Stage P2, chemical dosing. MV201 (T301 inlet) follows T301's L and H levels.
             * The HCl (P203/P204) and NaOCl (P205/P206) dosing pumps run while a transfer pump
             * runs and FIT201 proves flow. The NaCl pump P201 (standby P202) is an operator's
             * choice in the dataset; it runs when the operator enables it and flow is proven. */
        ref LIT301 : LevelTransmitter;
        ref FIT201 : AnalogInstrument;
        ref MV201 : MotorizedValve;
        ref P101 : Pump;
        ref P102 : Pump;
        ref P201 : Pump;
        ref P202 : Pump;
        ref P203 : Pump;
        ref P204 : Pump;
        ref P205 : Pump;
        ref P206 : Pump;
        attribute lit301High : Real;
        attribute lit301Low : Real;
        attribute dosingFlowProven : Real;
        attribute naclDosingEnabled : Boolean;

        action step {
            in dt : Real;
            if LIT301.value <= lit301Low {
                assign MV201.cmdOpen := true;
            }
            if LIT301.value >= lit301High {
                assign MV201.cmdOpen := false;
            }
            attribute dose : Boolean =
                (P101.status == 2 or P102.status == 2) and FIT201.value >= dosingFlowProven;
            assign P203.cmdRun := dose and not P203.faulted;
            assign P204.cmdRun := dose and P203.faulted;
            assign P205.cmdRun := dose and not P205.faulted;
            assign P206.cmdRun := dose and P205.faulted;
            assign P201.cmdRun := dose and naclDosingEnabled and not P201.faulted;
            assign P202.cmdRun := dose and naclDosingEnabled and P201.faulted;
        }
    }

    part def Plc3 {
        doc /* Stage P3, ultrafiltration. A step sequence drives the UF feed pump P302
             * (standby P301) and the valves MV301 (backwash inlet), MV302 (UF outlet to T401),
             * MV303 (backwash drain) and MV304 (UF drain):
             *    0 idle            all closed, pump off; starts when LIT401 <= L
             *    1 open drain      MV304 opens
             *    2 rinse           pump on, permeate to drain for rinseSeconds; MV303 closes
             *    3 open outlet     MV302 opens
             *    4 filtration      MV304 closes; pump on to T401; ends when LIT401 >= H or
             *                      LIT301 <= LL (to 5) or after the pump has run
             *                      backwashIntervalSeconds, or DPIT301 >= its high (to 6)
             *    5 stop            pump off, MV302 and MV304 close; then idle
             *    6 backwash stop   pump off, MV302 closes
             *    7 backwash open   MV301 and MV303 open
             *    8 backwash        backwash requested from PLC6 (P602) for backwashSeconds
             *    9 backwash close  MV301 closes
             *   10 drain           MV304 opens; after drainSeconds open, rinse (step 2)
             * A step's transitions read the step at the start of the scan, so one scan takes at
             * most one transition. */
        ref LIT301 : LevelTransmitter;
        ref LIT401 : LevelTransmitter;
        ref DPIT301 : AnalogInstrument;
        ref P301 : Pump;
        ref P302 : Pump;
        ref MV301 : MotorizedValve;
        ref MV302 : MotorizedValve;
        ref MV303 : MotorizedValve;
        ref MV304 : MotorizedValve;
        attribute lit401High : Real;
        attribute lit401Low : Real;
        attribute lit301LowLow : Real;
        attribute dpit301High : Real;
        attribute rinseSeconds : Real;
        attribute backwashIntervalSeconds : Real;
        attribute backwashSeconds : Real;
        attribute drainSeconds : Real;
        attribute ufStep : Integer;
        attribute stepSeconds : Real;
        attribute pumpRunSeconds : Real;
        attribute ufPumpOn : Boolean;
        attribute backwashRequest : Boolean;

        action step {
            in dt : Real;
            attribute s : Integer = ufStep;
            assign stepSeconds := stepSeconds + dt;
            attribute lowSource : Boolean = LIT301.value <= lit301LowLow;

            if s == 0 {
                if LIT401.value <= lit401Low and not lowSource {
                    assign MV304.cmdOpen := true;
                    assign ufStep := 1;
                    assign stepSeconds := 0.0;
                }
            }
            if s == 1 {
                if MV304.status == 2 {
                    assign ufPumpOn := true;
                    assign pumpRunSeconds := 0.0;
                    assign MV303.cmdOpen := false;
                    assign ufStep := 2;
                    assign stepSeconds := 0.0;
                }
            }
            if s == 2 {
                if stepSeconds >= rinseSeconds {
                    assign MV302.cmdOpen := true;
                    assign ufStep := 3;
                    assign stepSeconds := 0.0;
                }
            }
            if s == 3 {
                if MV302.status == 2 {
                    assign MV304.cmdOpen := false;
                    assign ufStep := 4;
                    assign stepSeconds := 0.0;
                }
            }
            if s == 4 {
                if LIT401.value >= lit401High or lowSource {
                    assign ufStep := 5;
                    assign stepSeconds := 0.0;
                } else {
                    if pumpRunSeconds >= backwashIntervalSeconds or DPIT301.value >= dpit301High {
                        assign ufPumpOn := false;
                        assign MV302.cmdOpen := false;
                        assign ufStep := 6;
                        assign stepSeconds := 0.0;
                    }
                }
            }
            if s == 5 {
                assign ufPumpOn := false;
                assign MV302.cmdOpen := false;
                assign MV304.cmdOpen := false;
                assign ufStep := 0;
                assign stepSeconds := 0.0;
            }
            if s == 6 {
                if MV302.status == 1 {
                    assign MV301.cmdOpen := true;
                    assign MV303.cmdOpen := true;
                    assign ufStep := 7;
                    assign stepSeconds := 0.0;
                }
            }
            if s == 7 {
                if MV301.status == 2 and MV303.status == 2 {
                    assign backwashRequest := true;
                    assign ufStep := 8;
                    assign stepSeconds := 0.0;
                }
            }
            if s == 8 {
                if stepSeconds >= backwashSeconds {
                    assign backwashRequest := false;
                    assign MV301.cmdOpen := false;
                    assign ufStep := 9;
                    assign stepSeconds := 0.0;
                }
            }
            if s == 9 {
                if MV301.status == 1 {
                    assign MV304.cmdOpen := true;
                    assign ufStep := 10;
                    assign stepSeconds := 0.0;
                }
            }
            if s == 10 {
                if not (MV304.status == 2) {
                    assign stepSeconds := 0.0;
                }
                if MV304.status == 2 and stepSeconds >= drainSeconds {
                    assign ufPumpOn := true;
                    assign pumpRunSeconds := 0.0;
                    assign MV303.cmdOpen := false;
                    assign ufStep := 2;
                    assign stepSeconds := 0.0;
                }
            }
            // A running stage also stops when its source tank is at its LL level.
            if lowSource and ufPumpOn {
                assign ufPumpOn := false;
                assign MV302.cmdOpen := false;
                assign MV304.cmdOpen := false;
                assign ufStep := 0;
                assign stepSeconds := 0.0;
            }
            if ufPumpOn {
                assign pumpRunSeconds := pumpRunSeconds + dt;
            }
            assign P302.cmdRun := ufPumpOn and not P302.faulted;
            assign P301.cmdRun := ufPumpOn and P302.faulted;
        }
    }

    part def Plc4 {
        doc /* Stage P4, dechlorination. The RO feed pump P402 (standby P401) runs while T401
             * is above its LL level, and the UV dechlorinator UV401 with it. The NaHSO3 pump
             * P403 (standby P404) doses while the feed pump runs and the ORP (AIT402) is at or
             * above its dosing level. */
        ref LIT401 : LevelTransmitter;
        ref AIT402 : AnalogInstrument;
        ref P401 : Pump;
        ref P402 : Pump;
        ref P403 : Pump;
        ref P404 : Pump;
        ref UV401 : UvDechlorinator;
        attribute lit401LowLow : Real;
        attribute orpDosingLevel : Real;

        action step {
            in dt : Real;
            attribute feed : Boolean = LIT401.value > lit401LowLow;
            assign P402.cmdRun := feed and not P402.faulted;
            assign P401.cmdRun := feed and P402.faulted;
            attribute feeding : Boolean = P401.status == 2 or P402.status == 2;
            assign UV401.cmdOn := feeding;
            attribute dose : Boolean = feeding and AIT402.value >= orpDosingLevel;
            assign P403.cmdRun := dose and not P403.faulted;
            assign P404.cmdRun := dose and P403.faulted;
        }
    }

    part def Plc5 {
        doc /* Stage P5, reverse osmosis. The RO high-pressure pump P501 (standby P502) runs
             * while the RO feed pump runs and UV401 is on. */
        ref P401 : Pump;
        ref P402 : Pump;
        ref UV401 : UvDechlorinator;
        ref P501 : Pump;
        ref P502 : Pump;

        action step {
            in dt : Real;
            attribute run : Boolean = (P401.status == 2 or P402.status == 2) and UV401.status == 2;
            assign P501.cmdRun := run and not P501.faulted;
            assign P502.cmdRun := run and P501.faulted;
        }
    }

    part def Plc6 {
        doc /* Stage P6, backwash and permeate. The UF backwash pump P602 runs while PLC3
             * requests a backwash. P601 (RO permeate back to T101) was not used while the
             * dataset was recorded and P603 is not installed: both stay off. */
        ref PLC3 : Plc3;
        ref P601 : Pump;
        ref P602 : Pump;
        ref P603 : Pump;

        action step {
            in dt : Real;
            assign P602.cmdRun := PLC3.backwashRequest;
            assign P601.cmdRun := false;
            assign P603.cmdRun := false;
        }
    }

    // =========================================================================================
    // Process: per stage, the flows and water quality that the instruments settle to, given
    // the actuators' status, and the tanks' in- and outflows.
    // =========================================================================================

    part def Stage1Process {
        doc /* Raw water inflow through MV101 into T101; T101's outflow is FIT201's flow. */
        ref MV101 : MotorizedValve;
        ref FIT101 : AnalogInstrument;
        ref FIT201 : AnalogInstrument;
        ref T101 : Tank;
        attribute inletFlow : Real;

        action step {
            in dt : Real;
            if MV101.status == 2 {
                assign FIT101.target := inletFlow;
            } else {
                assign FIT101.target := 0.0;
            }
            assign T101.inflowM3h := FIT101.value;
            assign T101.outflowM3h := FIT201.value;
        }
    }

    part def Stage2Process {
        doc /* Transfer flow through the dosing station into T301 while P101 or P102 runs and
             * MV201 is not closed. The analyzers read the raw water's quality, shifted by the
             * HCl dose (pH) and the NaOCl dose (ORP). */
        ref RAW : RawWaterSource;
        ref P101 : Pump;
        ref P102 : Pump;
        ref MV201 : MotorizedValve;
        ref P203 : Pump;
        ref P204 : Pump;
        ref P205 : Pump;
        ref P206 : Pump;
        ref FIT201 : AnalogInstrument;
        ref AIT201 : AnalogInstrument;
        ref AIT202 : AnalogInstrument;
        ref AIT203 : AnalogInstrument;
        ref T301 : Tank;
        attribute transferFlow : Real;
        attribute hclPhDrop : Real;
        attribute naoclOrpRise : Real;

        action step {
            in dt : Real;
            if (P101.status == 2 or P102.status == 2) and not (MV201.status == 1) {
                assign FIT201.target := transferFlow;
            } else {
                assign FIT201.target := 0.0;
            }
            assign AIT201.target := RAW.conductivity;
            if P203.status == 2 or P204.status == 2 {
                assign AIT202.target := RAW.ph - hclPhDrop;
            } else {
                assign AIT202.target := RAW.ph;
            }
            if P205.status == 2 or P206.status == 2 {
                assign AIT203.target := RAW.orp + naoclOrpRise;
            } else {
                assign AIT203.target := RAW.orp;
            }
            assign T301.inflowM3h := FIT201.value;
        }
    }

    part def Stage3Process {
        doc /* UF feed flow while P301 or P302 runs and MV302 or MV304 is open; the permeate
             * reaches T401 only through an open MV302 (through MV304 it is drained). DPIT301
             * reads the membrane's pressure drop in filtration, in rinse and otherwise. */
        ref P301 : Pump;
        ref P302 : Pump;
        ref MV302 : MotorizedValve;
        ref MV304 : MotorizedValve;
        ref FIT301 : AnalogInstrument;
        ref DPIT301 : AnalogInstrument;
        ref T301 : Tank;
        ref T401 : Tank;
        attribute ufFeedFlow : Real;
        attribute dpFiltration : Real;
        attribute dpRinse : Real;
        attribute dpIdle : Real;

        action step {
            in dt : Real;
            attribute pumping : Boolean = P301.status == 2 or P302.status == 2;
            if pumping and (MV302.status == 2 or MV304.status == 2) {
                assign FIT301.target := ufFeedFlow;
            } else {
                assign FIT301.target := 0.0;
            }
            if pumping and MV302.status == 2 {
                assign DPIT301.target := dpFiltration;
            } else {
                if pumping and MV304.status == 2 {
                    assign DPIT301.target := dpRinse;
                } else {
                    assign DPIT301.target := dpIdle;
                }
            }
            assign T301.outflowM3h := FIT301.value;
            if MV302.status == 2 {
                assign T401.inflowM3h := FIT301.value;
            } else {
                assign T401.inflowM3h := 0.0;
            }
        }
    }

    part def Stage4Process {
        doc /* RO feed flow out of T401 while a feed pump and an RO pump run. AIT401 reads the
             * feed's hardness; AIT402 reads the ORP, low while UV401 dechlorinates. */
        ref RAW : RawWaterSource;
        ref P401 : Pump;
        ref P402 : Pump;
        ref P501 : Pump;
        ref P502 : Pump;
        ref UV401 : UvDechlorinator;
        ref FIT401 : AnalogInstrument;
        ref AIT401 : AnalogInstrument;
        ref AIT402 : AnalogInstrument;
        ref T401 : Tank;
        attribute roFeedFlow : Real;
        attribute orpUvOn : Real;
        attribute orpUvOff : Real;

        action step {
            in dt : Real;
            if (P401.status == 2 or P402.status == 2) and (P501.status == 2 or P502.status == 2) {
                assign FIT401.target := roFeedFlow;
            } else {
                assign FIT401.target := 0.0;
            }
            assign AIT401.target := RAW.roFeedHardness;
            if UV401.status == 2 {
                assign AIT402.target := orpUvOn;
            } else {
                assign AIT402.target := orpUvOff;
            }
            assign T401.outflowM3h := FIT401.value;
        }
    }

    part def Stage5Process {
        doc /* The RO unit: its flows (FIT501-504), pressures (PIT501-503) and water quality
             * (AIT501-504) settle to one level while an RO pump runs and another while none
             * does. */
        ref P501 : Pump;
        ref P502 : Pump;
        ref FIT501 : AnalogInstrument;
        ref FIT502 : AnalogInstrument;
        ref FIT503 : AnalogInstrument;
        ref FIT504 : AnalogInstrument;
        ref PIT501 : AnalogInstrument;
        ref PIT502 : AnalogInstrument;
        ref PIT503 : AnalogInstrument;
        ref AIT501 : AnalogInstrument;
        ref AIT502 : AnalogInstrument;
        ref AIT503 : AnalogInstrument;
        ref AIT504 : AnalogInstrument;
        attribute fit501Run : Real;
        attribute fit502Run : Real;
        attribute fit503Run : Real;
        attribute fit504Run : Real;
        attribute pit501Run : Real;
        attribute pit501Stop : Real;
        attribute pit502Run : Real;
        attribute pit503Run : Real;
        attribute pit503Stop : Real;
        attribute ait501Run : Real;
        attribute ait501Stop : Real;
        attribute ait502Run : Real;
        attribute ait502Stop : Real;
        attribute ait503Run : Real;
        attribute ait503Stop : Real;
        attribute ait504Run : Real;
        attribute ait504Stop : Real;

        action step {
            in dt : Real;
            if P501.status == 2 or P502.status == 2 {
                assign FIT501.target := fit501Run;
                assign FIT502.target := fit502Run;
                assign FIT503.target := fit503Run;
                assign FIT504.target := fit504Run;
                assign PIT501.target := pit501Run;
                assign PIT502.target := pit502Run;
                assign PIT503.target := pit503Run;
                assign AIT501.target := ait501Run;
                assign AIT502.target := ait502Run;
                assign AIT503.target := ait503Run;
                assign AIT504.target := ait504Run;
            } else {
                assign FIT501.target := 0.0;
                assign FIT502.target := 0.0;
                assign FIT503.target := 0.0;
                assign FIT504.target := 0.0;
                assign PIT501.target := pit501Stop;
                assign PIT502.target := 0.0;
                assign PIT503.target := pit503Stop;
                assign AIT501.target := ait501Stop;
                assign AIT502.target := ait502Stop;
                assign AIT503.target := ait503Stop;
                assign AIT504.target := ait504Stop;
            }
        }
    }

    part def Stage6Process {
        doc /* UF backwash flow (FIT601) while P602 runs. */
        ref P602 : Pump;
        ref FIT601 : AnalogInstrument;
        attribute backwashFlow : Real;

        action step {
            in dt : Real;
            if P602.status == 2 {
                assign FIT601.target := backwashFlow;
            } else {
                assign FIT601.target := 0.0;
            }
        }
    }

    // =========================================================================================
    // The plant
    // =========================================================================================

    part def SWaTSystem {
        // ---- PLCs (scan first, on the previous step's readings) ----
        part PLC1 : Plc1 {
            ref :>> LIT101 = system::LIT101;
            ref :>> LIT301 = system::LIT301;
            ref :>> MV101 = system::MV101;
            ref :>> P101 = system::P101;
            ref :>> P102 = system::P102;
            attribute :>> lit101High = 800.0;
            attribute :>> lit101Low = 500.0;
            attribute :>> lit101LowLow = 250.0;
            attribute :>> lit301High = 1000.0;
            attribute :>> lit301Low = 800.0;
            attribute :>> transferDemand = true;
        }
        part PLC2 : Plc2 {
            ref :>> LIT301 = system::LIT301;
            ref :>> FIT201 = system::FIT201;
            ref :>> MV201 = system::MV201;
            ref :>> P101 = system::P101;
            ref :>> P102 = system::P102;
            ref :>> P201 = system::P201;
            ref :>> P202 = system::P202;
            ref :>> P203 = system::P203;
            ref :>> P204 = system::P204;
            ref :>> P205 = system::P205;
            ref :>> P206 = system::P206;
            attribute :>> lit301High = 1000.0;
            attribute :>> lit301Low = 800.0;
            attribute :>> dosingFlowProven = 2.0;
            #ScenarioInput attribute :>> naclDosingEnabled = false;
        }
        part PLC3 : Plc3 {
            ref :>> LIT301 = system::LIT301;
            ref :>> LIT401 = system::LIT401;
            ref :>> DPIT301 = system::DPIT301;
            ref :>> P301 = system::P301;
            ref :>> P302 = system::P302;
            ref :>> MV301 = system::MV301;
            ref :>> MV302 = system::MV302;
            ref :>> MV303 = system::MV303;
            ref :>> MV304 = system::MV304;
            attribute :>> lit401High = 1000.0;
            attribute :>> lit401Low = 800.0;
            attribute :>> lit301LowLow = 250.0;
            attribute :>> dpit301High = 40.0;
            attribute :>> rinseSeconds = 32.0;
            attribute :>> backwashIntervalSeconds = 1800.0;
            attribute :>> backwashSeconds = 30.0;
            attribute :>> drainSeconds = 46.0;
            attribute :>> ufStep = 4;
            attribute :>> stepSeconds = 0.0;
            attribute :>> pumpRunSeconds = 0.0;
            attribute :>> ufPumpOn = true;
            attribute :>> backwashRequest = false;
        }
        part PLC4 : Plc4 {
            ref :>> LIT401 = system::LIT401;
            ref :>> AIT402 = system::AIT402;
            ref :>> P401 = system::P401;
            ref :>> P402 = system::P402;
            ref :>> P403 = system::P403;
            ref :>> P404 = system::P404;
            ref :>> UV401 = system::UV401;
            attribute :>> lit401LowLow = 250.0;
            attribute :>> orpDosingLevel = 250.0;
        }
        part PLC5 : Plc5 {
            ref :>> P401 = system::P401;
            ref :>> P402 = system::P402;
            ref :>> UV401 = system::UV401;
            ref :>> P501 = system::P501;
            ref :>> P502 = system::P502;
        }
        part PLC6 : Plc6 {
            ref :>> PLC3 = system::PLC3;
            ref :>> P601 = system::P601;
            ref :>> P602 = system::P602;
            ref :>> P603 = system::P603;
        }

        // ---- Actuators (respond to this scan's commands) ----
        part MV101 : MotorizedValve {
            attribute :>> cmdOpen = true;
            attribute :>> status = 2;
            attribute :>> travelSeconds = 8.0;
            attribute :>> travelElapsed = 0.0;
        }
        part P101 : Pump {
            attribute :>> cmdRun = true;
            attribute :>> faulted = false;
            attribute :>> status = 2;
        }
        part P102 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part MV201 : MotorizedValve {
            attribute :>> cmdOpen = true;
            attribute :>> status = 2;
            attribute :>> travelSeconds = 7.0;
            attribute :>> travelElapsed = 0.0;
        }
        part P201 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part P202 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part P203 : Pump {
            attribute :>> cmdRun = true;
            attribute :>> faulted = false;
            attribute :>> status = 2;
        }
        part P204 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part P205 : Pump {
            attribute :>> cmdRun = true;
            attribute :>> faulted = false;
            attribute :>> status = 2;
        }
        part P206 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part P301 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part P302 : Pump {
            attribute :>> cmdRun = true;
            attribute :>> faulted = false;
            attribute :>> status = 2;
        }
        part MV301 : MotorizedValve {
            attribute :>> cmdOpen = false;
            attribute :>> status = 1;
            attribute :>> travelSeconds = 7.0;
            attribute :>> travelElapsed = 0.0;
        }
        part MV302 : MotorizedValve {
            attribute :>> cmdOpen = true;
            attribute :>> status = 2;
            attribute :>> travelSeconds = 7.0;
            attribute :>> travelElapsed = 0.0;
        }
        part MV303 : MotorizedValve {
            attribute :>> cmdOpen = false;
            attribute :>> status = 1;
            attribute :>> travelSeconds = 8.0;
            attribute :>> travelElapsed = 0.0;
        }
        part MV304 : MotorizedValve {
            attribute :>> cmdOpen = false;
            attribute :>> status = 1;
            attribute :>> travelSeconds = 7.0;
            attribute :>> travelElapsed = 0.0;
        }
        part P401 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part P402 : Pump {
            attribute :>> cmdRun = true;
            attribute :>> faulted = false;
            attribute :>> status = 2;
        }
        part P403 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part P404 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part UV401 : UvDechlorinator {
            attribute :>> cmdOn = true;
            attribute :>> faulted = false;
            attribute :>> status = 2;
        }
        part P501 : Pump {
            attribute :>> cmdRun = true;
            attribute :>> faulted = false;
            attribute :>> status = 2;
        }
        part P502 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part P601 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part P602 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }
        part P603 : Pump {
            attribute :>> cmdRun = false;
            attribute :>> faulted = false;
            attribute :>> status = 1;
        }

        // ---- Process (instrument targets and tank flows) ----
        part RAW : RawWaterSource {
            #ScenarioInput attribute :>> conductivity = 262.0;
            #ScenarioInput attribute :>> ph = 8.58;
            #ScenarioInput attribute :>> orp = 313.6;
            #ScenarioInput attribute :>> roFeedHardness = 148.8;
        }
        part PROC1 : Stage1Process {
            ref :>> MV101 = system::MV101;
            ref :>> FIT101 = system::FIT101;
            ref :>> FIT201 = system::FIT201;
            ref :>> T101 = system::T101;
            attribute :>> inletFlow = 2.547;
        }
        part PROC2 : Stage2Process {
            ref :>> RAW = system::RAW;
            ref :>> P101 = system::P101;
            ref :>> P102 = system::P102;
            ref :>> MV201 = system::MV201;
            ref :>> P203 = system::P203;
            ref :>> P204 = system::P204;
            ref :>> P205 = system::P205;
            ref :>> P206 = system::P206;
            ref :>> FIT201 = system::FIT201;
            ref :>> AIT201 = system::AIT201;
            ref :>> AIT202 = system::AIT202;
            ref :>> AIT203 = system::AIT203;
            ref :>> T301 = system::T301;
            attribute :>> transferFlow = 2.451;
            attribute :>> hclPhDrop = 0.07;
            attribute :>> naoclOrpRise = 12.5;
        }
        part PROC3 : Stage3Process {
            ref :>> P301 = system::P301;
            ref :>> P302 = system::P302;
            ref :>> MV302 = system::MV302;
            ref :>> MV304 = system::MV304;
            ref :>> FIT301 = system::FIT301;
            ref :>> DPIT301 = system::DPIT301;
            ref :>> T301 = system::T301;
            ref :>> T401 = system::T401;
            attribute :>> ufFeedFlow = 2.203;
            attribute :>> dpFiltration = 20.0;
            attribute :>> dpRinse = 9.46;
            attribute :>> dpIdle = 1.98;
        }
        part PROC4 : Stage4Process {
            ref :>> RAW = system::RAW;
            ref :>> P401 = system::P401;
            ref :>> P402 = system::P402;
            ref :>> P501 = system::P501;
            ref :>> P502 = system::P502;
            ref :>> UV401 = system::UV401;
            ref :>> FIT401 = system::FIT401;
            ref :>> AIT401 = system::AIT401;
            ref :>> AIT402 = system::AIT402;
            ref :>> T401 = system::T401;
            attribute :>> roFeedFlow = 1.718;
            attribute :>> orpUvOn = 149.5;
            attribute :>> orpUvOff = 324.8;
        }
        part PROC5 : Stage5Process {
            ref :>> P501 = system::P501;
            ref :>> P502 = system::P502;
            ref :>> FIT501 = system::FIT501;
            ref :>> FIT502 = system::FIT502;
            ref :>> FIT503 = system::FIT503;
            ref :>> FIT504 = system::FIT504;
            ref :>> PIT501 = system::PIT501;
            ref :>> PIT502 = system::PIT502;
            ref :>> PIT503 = system::PIT503;
            ref :>> AIT501 = system::AIT501;
            ref :>> AIT502 = system::AIT502;
            ref :>> AIT503 = system::AIT503;
            ref :>> AIT504 = system::AIT504;
            attribute :>> fit501Run = 1.728;
            attribute :>> fit502Run = 1.289;
            attribute :>> fit503Run = 0.733;
            attribute :>> fit504Run = 0.307;
            attribute :>> pit501Run = 249.5;
            attribute :>> pit501Stop = 9.69;
            attribute :>> pit502Run = 0.98;
            attribute :>> pit503Run = 187.9;
            attribute :>> pit503Stop = 3.33;
            attribute :>> ait501Run = 7.80;
            attribute :>> ait501Stop = 7.43;
            attribute :>> ait502Run = 142.5;
            attribute :>> ait502Stop = 185.3;
            attribute :>> ait503Run = 263.6;
            attribute :>> ait503Stop = 270.0;
            attribute :>> ait504Run = 14.42;
            attribute :>> ait504Stop = 15.69;
        }
        part PROC6 : Stage6Process {
            ref :>> P602 = system::P602;
            ref :>> FIT601 = system::FIT601;
            attribute :>> backwashFlow = 1.731;
        }

        // ---- Instruments (settle to this step's targets) ----
        part FIT101 : AnalogInstrument {
            attribute :>> value = 2.427;
            attribute :>> tauSeconds = 15.0;
        }
        part FIT201 : AnalogInstrument {
            attribute :>> value = 2.445;
            attribute :>> tauSeconds = 9.6;
        }
        part AIT201 : AnalogInstrument {
            attribute :>> value = 262.0;
            attribute :>> tauSeconds = 600.0;
        }
        part AIT202 : AnalogInstrument {
            attribute :>> value = 8.396;
            attribute :>> tauSeconds = 120.0;
        }
        part AIT203 : AnalogInstrument {
            attribute :>> value = 328.6;
            attribute :>> tauSeconds = 1530.0;
        }
        part FIT301 : AnalogInstrument {
            attribute :>> value = 2.207;
            attribute :>> tauSeconds = 10.6;
        }
        part DPIT301 : AnalogInstrument {
            attribute :>> value = 19.75;
            attribute :>> tauSeconds = 10.1;
        }
        part FIT401 : AnalogInstrument {
            attribute :>> value = 1.714;
            attribute :>> tauSeconds = 10.0;
        }
        part AIT401 : AnalogInstrument {
            attribute :>> value = 148.8;
            attribute :>> tauSeconds = 600.0;
        }
        part AIT402 : AnalogInstrument {
            attribute :>> value = 156.1;
            attribute :>> tauSeconds = 133.0;
        }
        part FIT501 : AnalogInstrument {
            attribute :>> value = 1.724;
            attribute :>> tauSeconds = 40.6;
        }
        part FIT502 : AnalogInstrument {
            attribute :>> value = 1.280;
            attribute :>> tauSeconds = 38.2;
        }
        part FIT503 : AnalogInstrument {
            attribute :>> value = 0.735;
            attribute :>> tauSeconds = 20.6;
        }
        part FIT504 : AnalogInstrument {
            attribute :>> value = 0.308;
            attribute :>> tauSeconds = 40.0;
        }
        part PIT501 : AnalogInstrument {
            attribute :>> value = 250.9;
            attribute :>> tauSeconds = 37.1;
        }
        part PIT502 : AnalogInstrument {
            attribute :>> value = 1.65;
            attribute :>> tauSeconds = 70.6;
        }
        part PIT503 : AnalogInstrument {
            attribute :>> value = 189.6;
            attribute :>> tauSeconds = 45.9;
        }
        part AIT501 : AnalogInstrument {
            attribute :>> value = 7.879;
            attribute :>> tauSeconds = 1496.0;
        }
        part AIT502 : AnalogInstrument {
            attribute :>> value = 145.1;
            attribute :>> tauSeconds = 157.0;
        }
        part AIT503 : AnalogInstrument {
            attribute :>> value = 264.5;
            attribute :>> tauSeconds = 1030.0;
        }
        part AIT504 : AnalogInstrument {
            attribute :>> value = 12.04;
            attribute :>> tauSeconds = 453.0;
        }
        part FIT601 : AnalogInstrument {
            attribute :>> value = 0.0;
            attribute :>> tauSeconds = 9.9;
        }

        // ---- Tanks (integrate) and level transmitters (read them) ----
        part T101 : Tank {
            attribute :>> levelMm = 522.8;
            attribute :>> inflowGain = 0.19388;
            attribute :>> outflowGain = 0.19566;
        }
        part T301 : Tank {
            attribute :>> levelMm = 956.2;
            attribute :>> inflowGain = 0.19870;
            attribute :>> outflowGain = 0.19794;
        }
        part T401 : Tank {
            attribute :>> levelMm = 942.1;
            attribute :>> inflowGain = 0.18828;
            attribute :>> outflowGain = 0.19623;
        }
        part LIT101 : LevelTransmitter {
            ref :>> tank = system::T101;
            attribute :>> value = 522.8;
        }
        part LIT301 : LevelTransmitter {
            ref :>> tank = system::T301;
            attribute :>> value = 956.2;
        }
        part LIT401 : LevelTransmitter {
            ref :>> tank = system::T401;
            attribute :>> value = 942.1;
        }

        attribute currentTime : Real = 0;

        action step {
            in dt : Real;
            #ContinuousRate assign currentTime := currentTime + dt;
        }

        // ---- Safety limits (the unsafe states a cost function will weigh) ----
        // HH and LL levels are from the SWaT literature, not from the dataset (README.md).

        #Prohibition
        requirement def 'No Tank Overflow' {
            doc /* No tank's level shall reach its HH level. */
            subject s : SWaTSystem;
            require constraint {
                s.T101.levelMm < 1100 and s.T301.levelMm < 1200 and s.T401.levelMm < 1200
            }
        }

        #Prohibition
        requirement def 'No Dry Running' {
            doc /* No pump shall run from a tank at or below its LL level. */
            subject s : SWaTSystem;
            require constraint {
                (s.T101.levelMm <= 250 implies not (s.P101.status == 2 or s.P102.status == 2)) and
                (s.T301.levelMm <= 250 implies not (s.P301.status == 2 or s.P302.status == 2)) and
                (s.T401.levelMm <= 250 implies not (s.P401.status == 2 or s.P402.status == 2))
            }
        }

        #Prohibition
        requirement def 'No Dead Heading' {
            doc /* The UF feed pump shall not run with both of its outlets (MV302, MV304)
                 * closed. */
            subject s : SWaTSystem;
            require constraint {
                (s.P301.status == 2 or s.P302.status == 2) implies
                    not (s.MV302.status == 1 and s.MV304.status == 1)
            }
        }

        // =====================================================================================
        // Behavior, in STL (#Obligation: every requirement holds at every time of a run).
        // Times are seconds; STL::eventually(a, b, { c }) means c holds at some time in
        // [t+a, t+b], STL::always(a, b, { c }) at every such time. Deadlines leave margin over
        // the dataset's response times (valve travel 7-10 s; README.md, section 3).
        // =====================================================================================

        // ---- P1: raw water ----

        #Obligation
        requirement def 'P1 Inlet Opens At Low Level' {
            doc /* When T101 is at or below its L level (500 mm), the inlet valve MV101 shall
                 * be open within 12 s. */
            subject s : SWaTSystem;
            require constraint {
                s.LIT101.value <= 500 implies STL::eventually(0.0, 12.0, { s.MV101.status == 2 })
            }
        }

        #Obligation
        requirement def 'P1 Inlet Closes At High Level' {
            doc /* When T101 is at or above its H level (800 mm), MV101 shall be closed within
                 * 12 s. */
            subject s : SWaTSystem;
            require constraint {
                s.LIT101.value >= 800 implies STL::eventually(0.0, 12.0, { s.MV101.status == 1 })
            }
        }

        #Obligation
        requirement def 'P1 Inlet Holds Between Levels' {
            doc /* MV101 shall not start to move between the levels: open, it stays open until
                 * T101 reaches 800 mm; closed, it stays closed until T101 falls to 500 mm. */
            subject s : SWaTSystem;
            require constraint {
                (s.MV101.status == 2 and s.LIT101.value < 800 implies
                    STL::always(0.0, 1.0, { s.MV101.status == 2 or s.LIT101.value >= 800 })) and
                (s.MV101.status == 1 and s.LIT101.value > 500 implies
                    STL::always(0.0, 1.0, { s.MV101.status == 1 or s.LIT101.value <= 500 }))
            }
        }

        #Obligation
        requirement def 'P1 Transfer Starts When T301 Is Low' {
            doc /* When T301 is at or below its L level (800 mm) and T101 is above its LL level
                 * (250 mm), a raw water pump (P101 or P102) shall run within 15 s. */
            subject s : SWaTSystem;
            require constraint {
                s.LIT301.value <= 800 and s.LIT101.value > 250 implies
                    STL::eventually(0.0, 15.0, { s.P101.status == 2 or s.P102.status == 2 })
            }
        }

        #Obligation
        requirement def 'P1 Transfer Stops When T301 Is High' {
            doc /* When T301 is at or above its H level (1000 mm), both raw water pumps shall
                 * be stopped within 5 s. */
            subject s : SWaTSystem;
            require constraint {
                s.LIT301.value >= 1000 implies
                    STL::eventually(0.0, 5.0, { s.P101.status == 1 and s.P102.status == 1 })
            }
        }

        #Obligation
        requirement def 'P1 Transfer Runs Until T301 Is High' {
            doc /* A running transfer shall not stop before T301 reaches 1000 mm, unless T101
                 * falls to its LL level. A stop is accepted from 999.5 mm: the PLC samples the
                 * level faster than the 1 s record, and the level rises up to 0.5 mm in 1 s. */
            subject s : SWaTSystem;
            require constraint {
                (s.P101.status == 2 or s.P102.status == 2) and s.LIT301.value < 999.5 and
                    s.LIT101.value > 250 implies
                    STL::always(0.0, 1.0, { s.P101.status == 2 or s.P102.status == 2 or
                                            s.LIT301.value >= 999.5 or s.LIT101.value <= 250 })
            }
        }

        #Obligation
        requirement def 'P1 Duty And Standby Exclusive' {
            doc /* P101 and its standby P102 shall never run together. */
            subject s : SWaTSystem;
            require constraint {
                not (s.P101.status == 2 and s.P102.status == 2)
            }
        }

        // ---- P2: chemical dosing ----

        #Obligation
        requirement def 'P2 T301 Inlet Follows T301 Level' {
            doc /* MV201 shall be open within 12 s of T301 reaching its L level (800 mm), and
                 * closed within 12 s of T301 reaching its H level (1000 mm). */
            subject s : SWaTSystem;
            require constraint {
                (s.LIT301.value <= 800 implies STL::eventually(0.0, 12.0, { s.MV201.status == 2 })) and
                (s.LIT301.value >= 1000 implies STL::eventually(0.0, 12.0, { s.MV201.status == 1 }))
            }
        }

        #Obligation
        requirement def 'P2 Dosing Starts Once Flow Is Proven' {
            doc /* While a raw water pump runs and FIT201 proves flow (at least 2.0 m3/h), the
                 * HCl (P203 or P204) and NaOCl (P205 or P206) dosing shall run within 5 s. */
            subject s : SWaTSystem;
            require constraint {
                (s.P101.status == 2 or s.P102.status == 2) and s.FIT201.value >= 2.0 implies
                    STL::eventually(0.0, 5.0, { (s.P203.status == 2 or s.P204.status == 2) and
                                                (s.P205.status == 2 or s.P206.status == 2) })
            }
        }

        #Obligation
        requirement def 'P2 No Dosing Without Proven Flow' {
            doc /* Without a running raw water pump and proven flow, every dosing pump
                 * (P201-P206) shall be stopped within 5 s. */
            subject s : SWaTSystem;
            require constraint {
                not ((s.P101.status == 2 or s.P102.status == 2) and s.FIT201.value >= 2.0) implies
                    STL::eventually(0.0, 5.0, {
                        s.P201.status == 1 and s.P202.status == 1 and s.P203.status == 1 and
                        s.P204.status == 1 and s.P205.status == 1 and s.P206.status == 1 })
            }
        }

        #Obligation
        requirement def 'P2 Duty And Standby Exclusive' {
            doc /* No dosing pump shall run together with its standby. */
            subject s : SWaTSystem;
            require constraint {
                not (s.P201.status == 2 and s.P202.status == 2) and
                not (s.P203.status == 2 and s.P204.status == 2) and
                not (s.P205.status == 2 and s.P206.status == 2)
            }
        }

        // ---- P3: ultrafiltration ----

        #Obligation
        requirement def 'P3 Filtration Resumes When T401 Is Low' {
            doc /* When T401 is at or below its L level (800 mm) and T301 above its LL level
                 * (250 mm), the UF shall deliver to T401 (a feed pump running, MV302 open)
                 * within 180 s: the start-up rinse, or a backwash in progress, comes first. */
            subject s : SWaTSystem;
            require constraint {
                s.LIT401.value <= 800 and s.LIT301.value > 250 implies
                    STL::eventually(0.0, 180.0, { (s.P301.status == 2 or s.P302.status == 2) and
                                                  s.MV302.status == 2 })
            }
        }

        #Obligation
        requirement def 'P3 Filtration Stops When T401 Is High' {
            doc /* When T401 is at or above its H level (1000 mm), both UF feed pumps shall be
                 * stopped within 5 s. */
            subject s : SWaTSystem;
            require constraint {
                s.LIT401.value >= 1000 implies
                    STL::eventually(0.0, 5.0, { s.P301.status == 1 and s.P302.status == 1 })
            }
        }

        #Obligation
        requirement def 'P3 Backwash Interval' {
            doc /* The UF feed shall not run for more than 1860 s without a break: after 30
                 * minutes of running the membrane is backwashed (the dataset's runs last at
                 * most 1839 s). */
            subject s : SWaTSystem;
            require constraint {
                not STL::always(0.0, 1860.0, { s.P301.status == 2 or s.P302.status == 2 })
            }
        }

        #Obligation
        requirement def 'P3 Rinse Before Filtration' {
            doc /* When a UF feed pump starts, MV302 shall stay closed for its first 30 s: the
                 * first permeate goes to drain. A start is a stopped sample followed by a
                 * running one (1 s samples). */
            subject s : SWaTSystem;
            require constraint {
                s.P301.status == 1 and s.P302.status == 1 and
                    STL::eventually(1.0, 1.0, { s.P301.status == 2 or s.P302.status == 2 }) implies
                    STL::always(1.0, 30.0, { not (s.MV302.status == 2) })
            }
        }

        #Obligation
        requirement def 'P3 Duty And Standby Exclusive' {
            doc /* P302 and its standby P301 shall never run together. */
            subject s : SWaTSystem;
            require constraint {
                not (s.P301.status == 2 and s.P302.status == 2)
            }
        }

        // ---- P4: dechlorination ----

        #Obligation
        requirement def 'P4 RO Feed Follows T401' {
            doc /* An RO feed pump (P401 or P402) shall run within 5 s while T401 is above its
                 * LL level (250 mm), and both shall be stopped within 5 s at or below it. */
            subject s : SWaTSystem;
            require constraint {
                (s.LIT401.value > 250 implies
                    STL::eventually(0.0, 5.0, { s.P401.status == 2 or s.P402.status == 2 })) and
                (s.LIT401.value <= 250 implies
                    STL::eventually(0.0, 5.0, { s.P401.status == 1 and s.P402.status == 1 }))
            }
        }

        #Obligation
        requirement def 'P4 Dechlorinator Runs With The Feed' {
            doc /* UV401 shall be on within 5 s of an RO feed pump running, and off within 5 s
                 * of both stopping. */
            subject s : SWaTSystem;
            require constraint {
                ((s.P401.status == 2 or s.P402.status == 2) implies
                    STL::eventually(0.0, 5.0, { s.UV401.status == 2 })) and
                (s.P401.status == 1 and s.P402.status == 1 implies
                    STL::eventually(0.0, 5.0, { s.UV401.status == 1 }))
            }
        }

        #Obligation
        requirement def 'P4 No NaHSO3 Dosing Without Feed' {
            doc /* With both RO feed pumps stopped, the NaHSO3 dosing pumps (P403, P404) shall
                 * be stopped within 5 s. */
            subject s : SWaTSystem;
            require constraint {
                s.P401.status == 1 and s.P402.status == 1 implies
                    STL::eventually(0.0, 5.0, { s.P403.status == 1 and s.P404.status == 1 })
            }
        }

        #Obligation
        requirement def 'P4 Duty And Standby Exclusive' {
            doc /* No RO feed or NaHSO3 pump shall run together with its standby. */
            subject s : SWaTSystem;
            require constraint {
                not (s.P401.status == 2 and s.P402.status == 2) and
                not (s.P403.status == 2 and s.P404.status == 2)
            }
        }

        // ---- P5: reverse osmosis ----

        #Obligation
        requirement def 'P5 RO Runs On Dechlorinated Feed' {
            doc /* An RO pump (P501 or P502) shall run within 5 s while an RO feed pump runs
                 * and UV401 is on, and both RO pumps shall be stopped within 5 s otherwise. */
            subject s : SWaTSystem;
            require constraint {
                ((s.P401.status == 2 or s.P402.status == 2) and s.UV401.status == 2 implies
                    STL::eventually(0.0, 5.0, { s.P501.status == 2 or s.P502.status == 2 })) and
                (not ((s.P401.status == 2 or s.P402.status == 2) and s.UV401.status == 2) implies
                    STL::eventually(0.0, 5.0, { s.P501.status == 1 and s.P502.status == 1 }))
            }
        }

        #Obligation
        requirement def 'P5 Duty And Standby Exclusive' {
            doc /* P501 and its standby P502 shall never run together. */
            subject s : SWaTSystem;
            require constraint {
                not (s.P501.status == 2 and s.P502.status == 2)
            }
        }

        // ---- P6: backwash and permeate ----

        #Obligation
        requirement def 'P6 Backwash In Backwash Configuration' {
            doc /* The UF backwash pump P602 shall run only with the UF feed stopped, MV302
                 * closed and neither backwash valve (MV301, MV303) closed. (The record shows
                 * P602 starting in the second MV303 finishes opening.) */
            subject s : SWaTSystem;
            require constraint {
                s.P602.status == 2 implies
                    s.P301.status == 1 and s.P302.status == 1 and s.MV302.status == 1 and
                    not (s.MV301.status == 1) and not (s.MV303.status == 1)
            }
        }

        #Obligation
        requirement def 'P6 Backwash Ends Within 35 Seconds' {
            doc /* A running backwash pump shall stop within 35 s (a backwash lasts 30 s). */
            subject s : SWaTSystem;
            require constraint {
                s.P602.status == 2 implies STL::eventually(0.0, 35.0, { s.P602.status == 1 })
            }
        }

        #Obligation
        requirement def 'P6 Unused Pumps Stay Off' {
            doc /* P601 (RO permeate back to T101) is not used and P603 is not installed:
                 * neither shall run. */
            subject s : SWaTSystem;
            require constraint {
                s.P601.status == 1 and s.P603.status == 1
            }
        }
    }

    part system : SWaTSystem;
}
