package DSTL {
 private import ScalarValues::*;
 item def Node;
 item def Expr :> Node { attribute unitName : String; }
 item def Formula :> Node;
 item def Signal :> Expr { attribute sourcePath : String; attribute role : String; }
 item def Parameter :> Expr { attribute value : Real; attribute sourcePath : String; attribute tunable : Boolean; }
 item def Literal :> Expr { attribute value : Real; }
 item def Add :> Expr { ref item left : Expr; ref item right : Expr; }
 item def Sub :> Expr { ref item left : Expr; ref item right : Expr; }
 item def Mul :> Expr { ref item left : Expr; ref item right : Expr; }
 item def Div :> Expr { ref item left : Expr; ref item right : Expr; }
 item def Abs :> Expr { ref item operand : Expr; }
 item def Comparison :> Formula {
  ref item left : Expr; ref item right : Expr;
  attribute scale : Real; attribute sourceRequirement : String;
 }
 item def Prop :> Formula { attribute sourcePath : String; attribute role : String; attribute sourceRequirement : String; }
 item def Le :> Comparison;
 item def Ge :> Comparison;
 item def Lt :> Comparison;
 item def Gt :> Comparison;
 item def And :> Formula { ref item left : Formula; ref item right : Formula; }
 item def Or :> Formula { ref item left : Formula; ref item right : Formula; }
 item def Not :> Formula { ref item operand : Formula; }
 item def Always :> Formula { ref item operand : Formula; attribute lowerSeconds : Real; attribute upperSeconds : Real; }
 item def Eventually :> Formula { ref item operand : Formula; attribute lowerSeconds : Real; attribute upperSeconds : Real; }
 item def Globally :> Formula { ref item operand : Formula; }
 item def Until :> Formula { ref item left : Formula; ref item right : Formula; attribute lowerSeconds : Real; attribute upperSeconds : Real; }
 item def Specification {
  attribute sourceFile : String; attribute sourceSha256 : String;
  attribute stepDurationSeconds : Real; attribute smoothingSharpness : Real;
  ref item root : Formula;
 }
}
