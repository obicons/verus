package Bootstrap {
 private import ScalarValues::*;
 private import DSTL::*;
 item bootstrap : Specification {
  attribute :>> sourceFile = "fixture.sysml";
  attribute :>> sourceSha256 = "0000000000000000000000000000000000000000000000000000000000000000";
  attribute :>> stepDurationSeconds = 0.1;
  attribute :>> smoothingSharpness = 10.0;
  item theta : Signal { attribute :>> unitName = "rad"; attribute :>> sourcePath = "system.plant.theta"; attribute :>> role = "physical"; }
  item limit : Parameter { attribute :>> unitName = "rad"; attribute :>> value = 0.35; attribute :>> sourcePath = "system.limit"; attribute :>> tunable = true; }
  item angle : Abs { attribute :>> unitName = "rad"; ref item :>> operand = theta; }
  item balance : Le { ref item :>> left = angle; ref item :>> right = limit; attribute :>> scale = 0.35; attribute :>> sourceRequirement = "balance"; }
  item safe : Always { ref item :>> operand = balance; attribute :>> lowerSeconds = 0.0; attribute :>> upperSeconds = 0.2; }
  ref item :>> root = safe;
 }
}
