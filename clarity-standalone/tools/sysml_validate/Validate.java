import java.nio.file.*;
import org.omg.sysml.interactive.SysMLInteractive;
import org.omg.sysml.interactive.SysMLInteractiveResult;
import org.eclipse.xtext.diagnostics.Severity;
public class Validate {
 public static void main(String[] args) throws Exception {
  if(args.length<2) throw new IllegalArgumentException("library directory and at least one file required");
  var engine=SysMLInteractive.getInstance();engine.loadLibrary(Path.of(args[0]).toAbsolutePath().toString());
  boolean failed=false;
  for(int i=1;i<args.length;i++) {
   var path=Path.of(args[i]);
   if(!Files.isRegularFile(path)) throw new IllegalArgumentException("missing file: "+path);
   var result=engine.process(Files.readString(path),true);
   if(result.getException()!=null){System.err.println(path+":error:"+result.getException());failed=true;}
   for(var issue:result.getIssues()) {System.err.println(path+":"+issue.getLineNumber()+":"+issue.getColumn()+":"+issue.getSeverity()+":"+issue.getMessage());}
   if(result.hasErrors()) failed=true;
   System.out.println("CHECKED "+path+" "+(!result.hasErrors() && result.getException()==null));
  }
  System.exit(failed?1:0);
 }
}
