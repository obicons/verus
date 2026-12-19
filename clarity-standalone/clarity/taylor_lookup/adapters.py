"""Replace only prediction constraints; retain the original public guards/selectors."""
import ctypes as C,math,time
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from pathlib import Path
from types import SimpleNamespace
from .common import HERE,REPO,q,inward,sha,bootstrap
from .lookup import LookupTable,NoPrediction
bootstrap()
from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield,NoCertifiedAction,exact,upward,downward
from clarity.dc_motor.shield import MotorShield,NoSafeAction as MotorNoAction
from clarity.cstr.shield import ReactorShield,NoSafeAction as ReactorNoAction
from clarity.prepared_devices.shield import PreparedShield,Decision
from clarity.prepared_devices.models import DeviceModel
from clarity.prepared_devices.timing import RuntimeTimings

class FirstOrderPendulum(PendulumLipschitzShield):
    """One native table lookup per decision. Each cell of the
    offline table holds the first-order Taylor rows that keep the angle safe
    over the hold and the precomputed first-order Taylor recovery rows that keep
    the end of the hold inside the recovery region. The admitted voltages are
    the cell's interval; the nearest one to the proposal is selected."""
    def __init__(self,path,*,epsilon=1e-6):
        super().__init__(path,epsilon=epsilon)
        self.prediction=LookupTable(Path(path).parent.name)   # the model folder of the SysML file
        import numpy as np
        import clarity.pendulum.recoverability as R
        self._W=np.array([[float(v) for v in r] for r in R.W]);self._K=-np.array([float(v) for v in R.K])   # backup u = -K.z
    def _backup(self,state):
        """The region's backup voltage, proven offline (recoverability.certified_data)
        to keep the angle safe over the hold and the end inside the region from
        every state in the region. Used only where the table cell has no interval."""
        import numpy as np
        z=np.asarray(state,float)
        if not float(z@self._W@z)<=1-1e-9:return None        # binary64 margin; outside: refuse
        return float(self._K@z)
    def _select_state(self,proposal,state,*,latent,state_box=None):
        """state_box: the table's interval for every state of the box (no backup for a box)."""
        started=time.perf_counter();self.calls+=1
        try:
            original=float(proposal)
            try:low,high=self.prediction.interval(state,state_box=state_box)
            except (NoPrediction,ValueError) as exc:
                u=self._backup(state) if state_box is None else None
                if u is None:raise NoCertifiedAction(str(exc)) from exc
                low=high=u
            V=float(self.voltage);low,high=max(low,-V),min(high,V)
            if low>high:raise NoCertifiedAction('empty table interval')
            if latent:
                fraction=(1+math.tanh(original))/2
                proposal=min(high,max(low,(1-fraction)*low+fraction*high))
            selected=min(high,max(low,float(proposal)))
            correction=abs(selected-float(proposal));intervened=selected!=float(proposal);self.interventions+=int(intervened)
            self.last=dict(proposal=float(proposal),action=selected,lower=low,upper=high)
            return selected,intervened,correction
        except NoCertifiedAction as exc:
            self.refusals+=1;self.last=dict(proposal=float(proposal),outcome='NO_CERTIFIED_ACTION',reason=str(exc));raise
        finally:self.elapsed_seconds+=time.perf_counter()-started
    def report(self):
        result=super().report();result.update(self.prediction.report,backend='first-order-action-lookup-v3',recoverability_active=True,
            decision='one table lookup: first-order Taylor safety rows and first-order Taylor recovery rows')
        return result

class ExecutableMotorPrediction:
    """Keep the existing nominal bridge-conversion budget around accepted volts."""
    def __init__(self,model):
        from clarity.dc_motor.bridge import rounding_budgets,BRIDGE_BUDGET
        from clarity.dc_motor.model import _MODEL
        self.prepared=LookupTable(_MODEL);self.budget=BRIDGE_BUDGET;self.limit=Q(str(model.V))
        from clarity.dc_motor.shield import recovery_bounds;_c,_z=recovery_bounds(model);self.initial_speed_bound=Q(math.ceil(_z+abs(_c)*model.exact_parameters.limit));self.rounding=rounding_budgets(model)
        self.report=dict(self.prepared.report,executed_voltage_conversion_budget=str(self.budget),rounding=self.rounding)
    def interval(self,state):
        lo,hi=self.prepared.interval(state)
        # The source bridge is bounded by the physical supply, including at rails.
        low=inward(q(lo)+self.budget,True) if q(lo)>-self.limit else lo
        high=inward(q(hi)-self.budget,False) if q(hi)<self.limit else hi
        if low>high:raise NoPrediction('empty interval after original bridge conversion allowance')
        return low,high
    def box_interval(self,state,state_box):
        """interval() for every state of state_box (the table's box lookup), the same bridge allowance."""
        lo,hi=self.prepared.interval(state,state_box=state_box)
        low=inward(q(lo)+self.budget,True) if q(lo)>-self.limit else lo
        high=inward(q(hi)-self.budget,False) if q(hi)<self.limit else hi
        if low>high:raise NoPrediction('empty interval after original bridge conversion allowance')
        return low,high
    def accepts(self,state,volts):
        if not math.isfinite(float(volts)):return False
        lo,hi=self.interval(state)
        return q(lo)<=q(float(volts))<=q(hi)

class FirstOrderMotor(MotorShield):
    """One native table lookup per decision: the cell's first-order
    Taylor current rows and precomputed first-order Taylor recovery rows, with
    the bridge conversion allowance; the nearest admitted voltage is selected."""
    def __init__(self,model):
        import numpy as np
        import clarity.dc_motor.taylor_recovery as MR
        self.model=model;self.taylor=ExecutableMotorPrediction(model)
        self.Iq,self.Vq=model.exact_parameters.limit,model.exact_supply.voltage
        self._W=np.array([[float(v) for v in r] for r in MR.W]);self._K=np.array([float(v) for v in MR.K])   # backup u = K.z
        self.certificate=dict(taylor_current_enclosure=self.taylor.report,backend='first-order-action-lookup-v3',
            decision='one table lookup: first-order Taylor current rows and first-order Taylor recovery rows',model_sha256=model.source_hash)
    def _backup(self,state):
        """The region's backup voltage, proven offline (taylor_recovery._certify) to
        keep the current within the limit over the hold and the end inside the
        region from every state in the region; used only where the cell has no interval."""
        import numpy as np
        z=np.asarray(state,float)
        if not float(z@self._W@z)<=1-1e-9:return None
        return float(self._K@z)
    def interval(self,state,state_box=None):
        """state_box: the table's interval for every state of the box (no backup for a box)."""
        try:lo,hi=self.taylor.interval(state) if state_box is None else self.taylor.box_interval(state,state_box)
        except (NoPrediction,ValueError) as exc:
            u=self._backup(state) if state_box is None else None
            if u is None:raise MotorNoAction(str(exc)) from exc
            return u,u
        V=float(self.model.V);lo,hi=max(float(lo),-V),min(float(hi),V)
        if lo>hi:raise MotorNoAction('empty table interval')
        return lo,hi
    def select(self,state,proposed_action,state_box=None):
        lo,hi=self.interval(state,state_box=state_box);V=self.model.V
        if lo==hi and state_box is None:return float(min(max(lo/V,-1.),1.)),True     # the backup voltage
        inset=min(1e-7,(hi-lo)/4)
        volts=min(max(float(proposed_action)*V,lo+inset),hi-inset)
        action=min(max(volts/V,-1.),1.)
        return float(action),bool(abs(action-float(proposed_action))>1e-8)
    def report(self):return self.certificate

class _ReactorRecoveryPieces:
    """Per-cell proven coolant pieces of the Taylor recovery rows
    (payload/reactor-recovery.npz, hashed in the lookup manifest; built and
    rechecked exactly by case-b/tables/build_reactor_table.py).
    Every state of a cell, with a coolant in one of its pieces, ends the hold
    inside a recovery ellipsoid (first-order Taylor prediction plus remainder,
    previous coolant = the coolant)."""
    def __init__(self,table):
        import numpy as np;name=table.name
        if not table.spec.get('recovery_sha256'):raise ValueError(name+' table has no recovery rows')
        path=HERE/'payload'/(name+'-recovery.npz')
        if sha(path)!=table.spec['recovery_sha256']:raise ValueError(name+' recovery payload changed')
        d=np.load(path);self.edges=[d['edges0'],d['edges1']];self.offsets=d['offsets'];self.pieces=d['pieces']
        self._exact=None   # the edges as exact rationals, once (the band cut compares them every decision)
    def _cells(self,state,box):
        import numpy as np
        ranges=[]
        for j in range(2):
            e=self.edges[j];lo,hi=(float(state[j]),float(state[j])) if box is None else (float(box[2*j]),float(box[2*j+1]))
            if not (e[0]<=lo<=hi<=e[-1]):return None
            a=min(int(np.searchsorted(e,lo,side='right'))-1,len(e)-2);b=min(int(np.searchsorted(e,hi,side='right'))-1,len(e)-2)
            ranges.append(range(a,b+1))
        return [i*(len(self.edges[1])-1)+k for i in ranges[0] for k in ranges[1]]
    def admitted(self,state,box=None,band=None):
        """Coolant pieces valid for every cell the state (or box) touches; with a band (lo, hi, lam) of the
        reaction invariant z = T + lam C that holds the true state (clarity/cstr/invariant_band.py), only the
        cells whose closed rectangle meets the band (exact rationals: z over the cell is
        [T0 + lam C0, T1 + lam C1], lam > 0)."""
        cells=self._cells(state,box)
        if cells is None:return []
        if band is not None and box is not None:
            lo,hi,lam=band;n1=len(self.edges[1])-1;keep=[]
            if self._exact is None:self._exact=[[Q.from_float(float(v)) for v in e] for e in self.edges]
            e0,e1=self._exact
            for c in cells:
                i,k=divmod(c,n1)
                if e1[k+1]+lam*e0[i+1]>=lo and e1[k]+lam*e0[i]<=hi:keep.append(c)
            cells=keep
            if not cells:return []
        out=None
        for c in cells:
            own=[(float(a),float(b)) for a,b in self.pieces[int(self.offsets[c]):int(self.offsets[c+1])]]
            if out is None:out=own
            else:out=[(max(a,c_),min(b,d)) for a,b in out for c_,d in own if max(a,c_)<=min(b,d)]
            if not out:return []
        return out or []

class FirstOrderReactor(ReactorShield):
    """The table: the admitted coolants are those of the table's
    Taylor safety rows, within the SysML actuator domain (coolant range and slew
    limit), inside one of the cell's Taylor recovery pieces (the end of the hold
    inside a recovery ellipsoid). Approved edge-cell backup, for a single state
    only: when nothing is admitted and the state with its previous coolant is
    inside a recovery ellipsoid, that ellipsoid's backup coolant (proven offline
    with first-order Taylor bounds, clarity/cstr/taylor_recovery.py). No
    exact-solution interval, no endpoint enclosure, no numerical endpoint gate.
    The returned endpoint is the SysML plant step (the plant, not a check)."""
    def __init__(self,model):
        super().__init__(model);from clarity.cstr.model import _MODEL
        self.prediction=LookupTable(_MODEL);self.recovery=_ReactorRecoveryPieces(self.prediction)
        self._union=None
    def _domain(self,previous_coolant):
        previous=float(previous_coolant)
        if not math.isfinite(previous):raise ValueError('nonfinite previous coolant')
        l=self.model.exact_limits;prev=Q.from_float(previous)
        lo=max(l.input[0],prev-l.slew);hi=min(l.input[1],prev+l.slew)
        if lo>hi:raise ReactorNoAction('previous coolant outside actuator domain')
        return lo,hi
    def pieces(self,state,previous_coolant,state_box=None,band=None):
        """Admitted coolant pieces (exact), widest first (band: _ReactorRecoveryPieces.admitted)."""
        lo,hi=self._domain(previous_coolant)
        try:a,b=self.prediction.interval(state,state_box=state_box,allowed=(float(lo),float(hi)))
        except NoPrediction:return []
        a,b=max(lo,exact(a)),min(hi,exact(b))
        out=[]
        for pa,pb in self.recovery.admitted(state,state_box,band):
            l,h=max(a,Q.from_float(pa)),min(b,Q.from_float(pb))
            if l<=h:out.append((l,h))
        return sorted(out,key=lambda p:p[0]-p[1])
    def interval(self,state,previous_coolant,reaction_bounds=None):
        got=self.pieces(state,previous_coolant)
        if not got:raise ReactorNoAction('no admitted coolant (safety and recovery rows within the slew window)')
        return got[0]
    def accepts(self,state,previous,coolant,endpoint=None,lower=None,upper=None):
        try:
            c=Q.from_float(float(coolant))
            if any(l<=c<=h for l,h in self.pieces(state,previous)):return True
            b=self._backup(state,previous)
            return b is not None and c==Q.from_float(b)
        except (ValueError,ArithmeticError,ReactorNoAction):return False
    def _backup(self,state,previous):
        """Edge-cell backup for a single state: the backup coolant of a recovery
        ellipsoid containing (state, previous), computed exactly and rounded to
        binary64 (the rounding, below 1e-13 K, is inside the proof's 1e-9 end
        slack); its range and slew are rechecked exactly after rounding."""
        if self._union is None:
            from clarity.cstr.taylor_recovery import ReactorTaylorRecovery
            self._union=ReactorTaylorRecovery(self.model).ellipses
        l=self.model.exact_limits;prev=Q.from_float(float(previous))
        for e in self._union:
            z=e.z(state,prev)
            if e.value(z)<=1-Q(1,10**6):
                u=float(e.backup(state,prev));uq=Q.from_float(u)
                if l.input[0]<=uq<=l.input[1] and abs(uq-prev)<=l.slew:return u
        return None
    def select(self,state,proposed_coolant,previous_coolant):
        from clarity.cstr.shield import CertifiedStep,_float_inward
        proposal=float(proposed_coolant)
        if not math.isfinite(proposal):raise ValueError('nonfinite coolant proposal')
        incoming=tuple(float(x) for x in state);previous=float(previous_coolant)
        best=None
        for lo,hi in self.pieces(incoming,previous):
            flo,fhi=_float_inward(lo,lower=True),_float_inward(hi,lower=False)
            if flo>fhi:continue
            u=min(max(proposal,flo),fhi)
            if best is None or abs(u-proposal)<abs(best-proposal):best=u
        if best is None:
            best=self._backup(incoming,previous)
            if best is None:raise ReactorNoAction('no admitted coolant and the state is outside the recovery union')
        endpoint,executed=self.model.transition(incoming,best,previous)
        return CertifiedStep(incoming,previous,best,tuple(endpoint),None,None,None,best!=proposal)
    def report(self):
        return dict(self.prediction.report,backend='first-order-action-lookup-v3',
            scope='table: first-order Taylor safety rows and Taylor recovery pieces within the SysML coolant range and slew limit; edge-cell backup for a single state')

class FirstOrderDevice(PreparedShield):
    def __init__(self,name,artifact_dir=None,model_path=None):
        self.model=DeviceModel(name,model_path);self.prediction=LookupTable(name,artifact_dir);self.directory=self.prediction.directory
        from clarity.methods import recovery;self._method=recovery(name)   # detected from the SysML (clarity.methods)
        self.certificate=self.prediction.report
        if self.prediction.source_hash!=self.model.source_hash:raise ValueError('table/SysML source binding mismatch')
        # Parent decide() remains unchanged: dimensions, invalid-input refusal,
        # epochs, pre/post deadlines and public Decision semantics are inherited.
        # The table is the only check (no native RK4 step library).
        source=self.model.source_hash.encode();table=self.prediction.spec['sha256'].encode()
        self.lib=SimpleNamespace(device_decide=self._decide_native,device_certificate_hash=lambda:table,device_source_hash=lambda:source)
        self._array=C.c_double*4;self._state=C.c_double*2;self._output=C.c_double*5
        self.timings=RuntimeTimings(self.model.dt)
    def _decide_native(self,box,state,proposal,simulate,out):
        """The table alone: the admitted interval is the table's for the
        box (Taylor safety rows and Taylor recovery rows); the approved edge-cell backup
        where a point's cell has none. No RK4 preflight, no bisection, no other check.
        The reported next state is the SysML plant step (the plant, not a check)."""
        point=tuple(state);bounds=tuple(box)
        if not math.isfinite(proposal):return 2
        for j in range(2):
            if not math.isfinite(bounds[2*j]) or not math.isfinite(bounds[2*j+1]) or bounds[2*j]>bounds[2*j+1] or not bounds[2*j]<=point[j]<=bounds[2*j+1]:return 2
        is_point=bounds==(point[0],point[0],point[1],point[1])
        try:lo,hi=self.prediction.interval(point,state_box=bounds)
        except NoPrediction:
            # Buck edge cells: the region's backup duty, proven offline
            # (buck_taylor_recovery._certify) for every state in the region;
            # only for a point (no uncertainty box).
            u=self._backup(point) if self._method=='offset' and is_point else None
            if u is None:return 1
            lo=hi=u
        if self._method=='concave':
            # Tanks Taylor recovery pieces: admitted = table interval within one of
            # the pieces of every cell the box touches (payload/tanks-recovery.npz); approved
            # edge-cell backup for a single state inside a recovery ellipsoid.
            got=[(max(lo,a),min(hi,b)) for a,b in self._tanks_recovery().admitted(point,None if is_point else bounds) if max(lo,a)<=min(hi,b)]
            if not got:
                u=self._tanks_backup(point) if is_point else None
                if u is None:return 1
                got=[(u,u)]
            best=None
            for a,b in got:
                c=min(b,max(a,proposal))
                if best is None or abs(c-proposal)<abs(best[0]-proposal):best=(c,a,b)
            u,lo,hi=best
        else:u=min(hi,max(lo,proposal))
        out[0]=u;out[1]=lo;out[2]=hi;out[3]=point[0];out[4]=point[1]
        if simulate:
            out[3],out[4]=self.model.step(point,u)
        return 0
    def _tanks_recovery(self):
        if not hasattr(self,'_tr_pieces'):self._tr_pieces=_ReactorRecoveryPieces(self.prediction)
        return self._tr_pieces
    def _tanks_backup(self,state):
        """Backup voltage of a tanks recovery ellipsoid containing the state (exact
        membership with margin), proven offline (tanks_taylor_recovery._certify) to end
        the hold inside it and to stay within the SysML input range; the binary64 rounding of the
        voltage (< 1e-14 V) is inside the proof's 1e-9 end slack."""
        from fastq import Q as _Q
        if not hasattr(self,'_tr_union'):
            from clarity.prepared_devices.tanks_taylor_recovery import TanksTaylorRecovery
            self._tr_union=TanksTaylorRecovery(self.model).ellipses
        for e in self._tr_union:
            if e.value(e.z(state))<=1-_Q(1,10**6):
                u=float(e.backup(state))
                lo,hi=self.model.action_bounds   # the SysML pump range
                if lo<=u<=hi:return u
        return None
    def _backup(self,state):
        import numpy as np
        import clarity.prepared_devices.buck_taylor_recovery as BR
        if not hasattr(self,'_W'):
            self._W=np.array([[float(v) for v in r] for r in BR.W]);self._K=np.array([float(v) for v in BR.K])
            # The recovery centre: the SysML operating point (inductor current, target voltage).
            self._X0=np.array(tuple(map(float,BR.BuckTaylorRecovery(self.model).X0)));self._U0=float(BR.U0)
        z=np.asarray(state,float)-self._X0
        if not float(z@self._W@z)<=1-1e-9:return None        # binary64 margin; outside: refuse
        return min(1.,max(0.,self._U0+float(self._K@z)))
    def decide(self,*args,**kwargs):
        start=time.perf_counter_ns();decision=super().decide(*args,**kwargs);elapsed=time.perf_counter_ns()-start
        self.timings.add('shield_table',elapsed)
        self.timings.add('shield_'+('projected' if decision.projected else 'pass' if decision.accepted else 'refused'),elapsed)
        return decision
