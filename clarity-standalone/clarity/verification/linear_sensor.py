"""Sensor prediction and memory identities calculated from extracted equations."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import numpy as np
from .linear_kf import matrix,mm,mv,transpose
import math


def solve(a,b):
    """An exactly checked solution; free coordinates are chosen as zero."""
    rows=[list(row)+[value] for row,value in zip(a,b)]
    columns=len(a[0]);pivots=[];cursor=0
    for column in range(columns):
        found=next((i for i in range(cursor,len(rows)) if rows[i][column]),None)
        if found is None:continue
        rows[cursor],rows[found]=rows[found],rows[cursor]
        pivot=rows[cursor][column];rows[cursor]=[v/pivot for v in rows[cursor]]
        for i in range(len(rows)):
            if i!=cursor:
                factor=rows[i][column];rows[i]=[v-factor*w for v,w in zip(rows[i],rows[cursor])]
        pivots.append(column);cursor+=1
        if cursor==len(rows):break
    if any(not any(row[:-1]) and row[-1] for row in rows):raise ValueError('source sensor identity does not close')
    result=[Q(0)]*columns
    for i,column in enumerate(pivots):result[column]=rows[i][-1]
    if mv(a,result)!=list(b):raise ValueError('source sensor identity failed exact verification')
    return result


class ExtractedSensorModel:
    def __init__(self,physics):
        spec=physics.source_spec;kf=physics.generated_kf
        self.fields=spec['full_reading_fields'];self.n=len(spec['state_fields']);self.u=len(spec['input_symbols'])
        full=matrix(spec['full_observation']);offset=list(map(Q,spec['full_observation_offset']))
        hx=[row[:self.n] for row in full]
        independent=[]
        for index,row in enumerate(hx):
            if not any(row):continue
            if not independent:independent.append(index);continue
            try:solve(transpose([hx[i] for i in independent]),row)
            except ValueError:independent.append(index)
        if not independent:raise ValueError('source sensor has no state measurements')
        self.independent=independent;self.dependent=[i for i in range(len(full)) if i not in independent]
        lift=[solve(transpose([hx[i] for i in independent]),row) for row in hx]
        memory=[];memory_offset=[]
        for row,shift in zip(matrix(spec['memory_update']),map(Q,spec['memory_offset'])):
            coefficients=solve(transpose(full),row)
            memory.append(coefficients);memory_offset.append(shift-sum(a*b for a,b in zip(coefficients,offset)))
        residual=[];residual_offset=[]
        for row,shift,lifting in zip(full,offset,lift):
            residual.append([value-sum(weight*full[i][j] for weight,i in zip(lifting,independent)) for j,value in enumerate(row)])
            residual_offset.append(shift-sum(weight*offset[i] for weight,i in zip(lifting,independent)))
        hm=[row[self.n+self.u:] for row in residual]
        previous=mm(hm,memory) if memory else [[Q(0)]*len(full) for _ in full]
        bias=[value+extra for value,extra in zip(residual_offset,mv(hm,memory_offset))] if memory else residual_offset
        self._liftq=lift;self._previousq=previous;self._biasq=bias
        self._inputq=[row[self.n:self.n+self.u] for row in residual]
        self._hmq=hm;self._memoryq=memory;self._memory_biasq=memory_offset
        self._fullq=full;self._offsetq=offset
        self._inverseq=matrix(kf['inverse_coordinates'])
        self._spec=spec
        from .linear_contract import SourceProgram
        program=SourceProgram(physics.source_path if hasattr(physics,'source_path') else physics.path,spec)
        self._sensor_nodes=program.record['sensor'];self._memory_nodes=program.record['memory']
        self._symbols=program.record
        self._selectorq=matrix(program.record['selector_matrix'])
        self._selector_offsetq=list(map(Q,program.record['selector_offset']))
        self._fixed_allowance=None
        self._lift=np.array(lift,float);self._previous=np.array(previous,float)
        self._input=np.array([row[self.n:self.n+self.u] for row in residual],float);self._bias=np.array(bias,float)
        self._memory=np.array(memory,float);self._memory_bias=np.array(memory_offset,float)
        self._full=np.array(full,float);self._offset=np.array(offset,float)
        self._inverse=np.array(matrix(kf['inverse_coordinates']),float)
        self._coordinate_offset=np.array(list(map(Q,spec['coordinate_offset'])),float)
        selected=[row[:self.n] for row in matrix(spec['observation'])]
        self._score_liftq=[solve(transpose(selected),row) for row in hx]
        self.lift=np.array(self._score_liftq,float)
        from .linear_kf import eye
        if mm(self._selectorq,self._score_liftq)!=eye(len(selected)):
            raise ValueError('selected innovations do not parameterize the joint covariance support')
        # A backwards-compatible diagnostic value, calculated from the source.
        self.b=float(self._lift[self.dependent[0],0]) if self.dependent else 0.
        from clarity.uniform_model import load
        from .linear_spec import sensor_operations
        operations=sensor_operations(load(physics.source_path if hasattr(physics,'source_path') else physics.path))+sum(len(row) for row in full+previous+lift)+len(offset)
        unit=np.finfo(float).eps
        self._rounding=operations*unit/(1-operations*unit)

    def predict(self,basis,previous,executed_input=0.):
        basis=np.asarray(basis,float);previous=np.asarray(previous,float)[...,:len(self.fields)]
        held=np.asarray(executed_input,float)
        if held.ndim==0:held=np.array([held])
        return basis@self._lift.T+previous@self._previous.T+held@self._input.T+self._bias

    def rates(self,basis,previous):
        return self.predict(basis,previous)[...,self.dependent]

    def full_prediction(self,estimate,previous,executed_input):
        physical=self._inverse@(np.asarray(estimate,float)-self._coordinate_offset)
        prior=np.asarray(previous,float)[...,:len(self.fields)]
        memory=self._memory@prior+self._memory_bias
        arguments=np.r_[physical,np.atleast_1d(executed_input),memory]
        return self._full@arguments+self._offset

    def covariance(self,selected_covariance):
        return self.lift@selected_covariance@self.lift.T

    def dependency(self,received,previous,executed_input=0.):
        received=np.asarray(received,float)[...,:len(self.fields)]
        previous=np.asarray(previous,float)[...,:len(self.fields)]
        expected=self.predict(received[...,self.independent],previous,executed_input)
        residual=received[...,self.dependent]-expected[...,self.dependent]
        magnitude=1+np.abs(received)+np.abs(received[...,self.independent])@np.abs(self._lift).T+np.abs(previous)@np.abs(self._previous).T+np.abs(self._bias)
        allowance=self._rounding*magnitude[...,self.dependent]
        return residual,np.any(np.abs(residual)>allowance,axis=-1)


    def _allowance_from_values(self,values,*,rounded=True):
        """Bound only binary64 evaluation error in the source sensor graph.

        These are arithmetic enclosures, not physical disturbances or extra
        sensor variances. Source memory assignments that copy an emitted field
        have zero reconstruction error, including under accepted forged history.
        """
        from .linear_contract import evaluate
        from .linear_bounds import FloatBound,upper
        full_error=[evaluate(node,values,FloatBound).error for node in self._sensor_nodes]
        memory_error=[]
        for node,row in zip(self._memory_nodes,self._memoryq):
            direct=next((i for i,field in enumerate(self._sensor_nodes) if node==field),None)
            if direct is not None and row==[Q(j==direct) for j in range(len(self.fields))]:
                memory_error.append(Q(0))
            else:
                error=evaluate(node,values,FloatBound).error
                memory_error.append(error+sum(abs(a)*b for a,b in zip(row,full_error)))
        exact=[error+sum(abs(a)*full_error[j] for a,j in zip(lift,self.independent))+
               sum(abs(a)*b for a,b in zip(hm,memory_error))
               for error,lift,hm in zip(full_error,self._liftq,self._hmq)]
        return [upper(v) for v in exact] if rounded else exact

    def set_source_domain(self,bounds):
        """Use the existing certified source domains; no new tuning parameters."""
        from .linear_bounds import FloatBound
        physical=bounds.get('source_domain',bounds.get('physical_domain'))
        domains=list(map(Q,physical))+[Q(bounds['input_bound'])]*self.u+list(map(Q,bounds.get('sensor_memory_domain',bounds.get('memory_domain',[]))))
        symbols=self._symbols['state_symbols']+self._symbols['input_symbols']+self._symbols['memory_symbols']
        if len(domains)!=len(symbols):raise ValueError('joint sensor domain dimension mismatch')
        self._fixed_allowance=self._allowance_from_values(dict(zip(symbols,map(FloatBound.variable,domains))))

    def _local_values(self,received,previous,executed_input):
        """The magnitudes the local allowance is evaluated at, by symbol."""
        direct={node[1]:received[i] for i,node in enumerate(self._sensor_nodes) if node[0]=='ref'}
        def references(node):
            if node[0]=='ref':return {node[1]}
            return set().union(*(references(part) for part in node[1:] if isinstance(part,list)))
        required=set().union(*(references(node) for node in self._sensor_nodes+self._memory_nodes))
        used=required.intersection(self._symbols['state_symbols'])
        if used-set(direct):raise ValueError('joint sensor requires the certified source domain')
        for node,row in zip(self._memory_nodes,self._memoryq):
            if not any(node==field and row==[Q(j==i) for j in range(len(self.fields))]
                       for i,field in enumerate(self._sensor_nodes)):
                raise ValueError('joint sensor memory requires the certified source domain')
        memory=[a+b for a,b in zip(mv(self._memoryq,previous),self._memory_biasq)]
        values={symbol:abs(direct.get(symbol,Q(0))) for symbol in self._symbols['state_symbols']}
        values.update({symbol:abs(v) for symbol,v in zip(self._symbols['input_symbols'],executed_input)})
        values.update({symbol:abs(v) for symbol,v in zip(self._symbols['memory_symbols'],memory)})
        return values

    def _batch_prepare(self):
        """The local allowance, before its final decimal rounding, is an exact
        affine function of the symbol magnitudes: FloatBound propagates
        magnitudes and errors linearly through the source's affine sensor
        graph. Derive that function exactly and check it at further points."""
        from .linear_bounds import FloatBound
        import random
        symbols=self._symbols['state_symbols']+self._symbols['input_symbols']+self._symbols['memory_symbols']
        def terms(values):
            return self._allowance_from_values({k:FloatBound.variable(v) for k,v in values.items()},rounded=False)
        zero=terms({k:Q(0) for k in symbols})
        columns=[[a-b for a,b in zip(terms({k:Q(int(k==j)) for k in symbols}),zero)] for j in symbols]
        rng=random.Random(20261113)
        for _ in range(6):
            point={k:Q(rng.randint(0,10**6),rng.randint(1,10**3)) for k in symbols}
            expected=[c+sum(col[i]*point[k] for col,k in zip(columns,symbols)) for i,c in enumerate(zero)]
            if terms(point)!=expected:raise ValueError('joint sensor allowance is not affine in its magnitudes')
        self._batch=dict(symbols=symbols,constant=np.array([float(v) for v in zero]),
                         slope=np.array([[float(col[i]) for col in columns] for i in range(len(zero))]))
        fields=len(self.fields)
        # Exact support coefficients, rounded once to binary64 for screening.
        self._batch.update(lift=np.array([[float(v) for v in row] for row in self._liftq]),
                           previous=np.array([[float(v) for v in row] for row in self._previousq]),
                           inputs=np.array([[float(v) for v in row] for row in self._inputq]),
                           bias=np.array([float(v) for v in self._biasq]),
                           memory=np.array([[float(v) for v in row] for row in self._memoryq]),
                           memory_bias=np.array([float(v) for v in self._memory_biasq]),
                           direct=[next((i for i,node in enumerate(self._sensor_nodes) if node==['ref',s]),None)
                                   for s in self._symbols['state_symbols']],fields=fields)
        # Each mismatch row as integer coefficients over (received, previous,
        # inputs) and an integer constant, after scaling by its denominators:
        # evaluated error-free in binary64 when every scaled coefficient is
        # exactly representable.
        from math import lcm
        rows=[]
        for d in range(fields):
            coefficients=[Q(int(d==j)) for j in range(fields)]
            for weight,i in zip(self._liftq[d],self.independent):coefficients[i]-=weight
            coefficients+=[-v for v in self._previousq[d]]+[-v for v in self._inputq[d]]+[-self._biasq[d]]
            scale=lcm(*[c.denominator for c in coefficients])
            integers=[int(c*scale) for c in coefficients]
            if any(abs(v)>=2**52 for v in integers)+(scale>=2**52):rows=None;break
            rows.append((scale,integers))
        self._batch['integer_rows']=rows
        return self._batch

    def support_alarm(self,received,previous,executed_input):
        """Rows whose reported packet lies outside the joint detector's
        source-defined support: exactly joint_innovation's infinite-energy
        decision. Rows are decided in binary64 with rigorous margins on both
        the mismatch and the allowance; a row inside those margins is decided
        in exact arithmetic, as joint_innovation does."""
        b=getattr(self,'_batch',None) or self._batch_prepare()
        received=np.asarray(received,float)[...,:b['fields']];previous=np.asarray(previous,float)[...,:b['fields']]
        inputs=np.asarray(executed_input,float).reshape(len(received),-1)
        eps=np.finfo(float).eps
        if b['integer_rows'] is not None:
            # Error-free products and compensated sums: the mismatch to about
            # eps^2 of its terms, so only genuine ties need exact arithmetic.
            values=np.column_stack([received,previous,inputs,np.ones(len(received))])
            mismatch=np.empty_like(received);mismatch_error=np.empty_like(received)
            for d,(scale,integers) in enumerate(b['integer_rows']):
                total=np.zeros(len(received));carry=np.zeros(len(received));size=np.zeros(len(received))
                for k,c in enumerate(integers):
                    if not c:continue
                    x=values[:,k];product=c*x
                    hi_x=(134217729.0*x)-((134217729.0*x)-x);lo_x=x-hi_x
                    hi_c=(134217729.0*c)-((134217729.0*c)-c);lo_c=c-hi_c
                    error=((hi_c*hi_x-product)+hi_c*lo_x+lo_c*hi_x)+lo_c*lo_x
                    s=total+product;back=s-total;carry+=(total-(s-back))+(product-back)+error;total=s
                    size+=np.abs(product)
                mismatch[:,d]=np.abs(total+carry)/scale
                mismatch_error[:,d]=(16*len(integers)*eps*eps*size+np.abs(total+carry)*eps)/scale+np.finfo(float).tiny
        else:
            basis=received[:,self.independent]
            support=basis@b['lift'].T+previous@b['previous'].T+inputs@b['inputs'].T+b['bias']
            mismatch=np.abs(received-support)
            terms=2+len(self.independent)+b['fields']+inputs.shape[1]
            scale=(np.abs(received)+np.abs(basis)@np.abs(b['lift']).T+np.abs(previous)@np.abs(b['previous']).T
                   +np.abs(inputs)@np.abs(b['inputs']).T+np.abs(b['bias']))
            mismatch_error=4*terms*eps*scale+np.finfo(float).tiny
        memory=previous@b['memory'].T+b['memory_bias'] if len(b['memory']) else np.zeros((len(received),0))
        states=np.column_stack([np.abs(received[:,i]) if i is not None else np.zeros(len(received)) for i in b['direct']])
        magnitudes=np.column_stack([states,np.abs(inputs),np.abs(memory)])
        allowance=magnitudes@b['slope'].T+b['constant']
        allowance_error=4*(magnitudes.shape[1]+2)*eps*(np.abs(magnitudes)@np.abs(b['slope']).T+np.abs(b['constant']))+1e-27
        surely_out=np.any(mismatch-mismatch_error>allowance+allowance_error,axis=-1)
        surely_in=np.all(mismatch+mismatch_error<=allowance-allowance_error,axis=-1)
        alarm=surely_out.copy()
        for row in np.flatnonzero(~surely_out&~surely_in):
            q=lambda values:[Q(float(v)) for v in values]
            r,prev,u=q(received[row]),q(previous[row]),q(inputs[row])
            exact_support=[a+c+d+e for a,c,d,e in zip(mv(self._liftq,[r[i] for i in self.independent]),
                           mv(self._previousq,prev),mv(self._inputq,u),self._biasq)]
            limit=self._local_allowance(r,prev,u)
            alarm[row]=any(abs(a-c)>lim for a,c,lim in zip(r,exact_support,limit))
        return alarm

    def _local_allowance(self,received,previous,executed_input):
        # The standalone encoder uses direct angle readings and memory copies.
        # Every referenced physical coordinate must be directly reconstructible;
        # other source models supply their already-certified source domain.
        from .linear_bounds import FloatBound
        direct={node[1]:received[i] for i,node in enumerate(self._sensor_nodes) if node[0]=='ref'}
        def references(node):
            if node[0]=='ref':return {node[1]}
            return set().union(*(references(part) for part in node[1:] if isinstance(part,list)))
        required=set().union(*(references(node) for node in self._sensor_nodes+self._memory_nodes))
        used=required.intersection(self._symbols['state_symbols'])
        if used-set(direct):raise ValueError('joint sensor requires the certified source domain')
        values={symbol:FloatBound.variable(abs(direct.get(symbol,Q(0)))) for symbol in self._symbols['state_symbols']}
        inputs=list(executed_input)
        values.update({symbol:FloatBound.variable(abs(v)) for symbol,v in zip(self._symbols['input_symbols'],inputs)})
        memory=[a+b for a,b in zip(mv(self._memoryq,previous),self._memory_biasq)]
        for node,row in zip(self._memory_nodes,self._memoryq):
            if not any(node==field and row==[Q(j==i) for j in range(len(self.fields))]
                       for i,field in enumerate(self._sensor_nodes)):
                raise ValueError('joint sensor memory requires the certified source domain')
        values.update({symbol:FloatBound.variable(abs(v)) for symbol,v in zip(self._symbols['memory_symbols'],memory)})
        return self._allowance_from_values(values)

    def joint_innovation(self,received,previous,prediction,executed_input,selected_residual,selected_covariance,*,inverse=None):
        """One full-packet innovation and its degenerate quadratic score.

        With covariance V=L S L^T, the score is r^T V^+ r on its
        source-defined affine support and +infinity outside it. A pseudoinverse
        alone would erase attacks in the zero-variance directions. Binary64
        source evaluation is enclosed before deciding membership in that support.
        There is one score and one downstream CUSUM alarm.
        """
        from .kf_certificate_replay import positive_inverse
        convert=lambda values:[v if isinstance(v,Q) else Q(float(v)) for v in values]
        received=convert(received);previous=convert(previous);prediction=convert(prediction);inputs=convert(executed_input)
        if len(received)!=len(self.fields) or len(previous)!=len(self.fields) or len(inputs)!=self.u:
            raise ValueError('joint innovation dimensions mismatch')
        physical=mv(self._inverseq,[a-Q(b) for a,b in zip(prediction,self._spec['coordinate_offset'])])
        memory=[a+b for a,b in zip(mv(self._memoryq,previous),self._memory_biasq)]
        expected=[a+b for a,b in zip(mv(self._fullq,physical+inputs+memory),self._offsetq)]
        # Lift the actual generated KF observation mean, including its checked
        # coefficient rounding, into full reported-channel coordinates.
        selected=convert(selected_residual)
        observed=[a+b for a,b in zip(mv(self._selectorq,received),self._selector_offsetq)]
        nominal=[a+b for a,b in zip(mv(self._selectorq,expected),self._selector_offsetq)]
        shift=mv(self._score_liftq,[a-r-b for a,r,b in zip(observed,selected,nominal)])
        expected=[a+b for a,b in zip(expected,shift)]
        residual=[a-b for a,b in zip(received,expected)]
        reduced=mv(self._selectorq,residual)
        if reduced!=selected:raise ValueError('joint innovation projection failed exact verification')
        basis=[received[i] for i in self.independent]
        support=[a+b+c+d for a,b,c,d in zip(mv(self._liftq,basis),mv(self._previousq,previous),mv(self._inputq,inputs),self._biasq)]
        allowance=self._fixed_allowance
        if allowance is None:allowance=self._local_allowance(received,previous,inputs)
        mismatch=[a-b for a,b in zip(received,support)]
        cached=getattr(self,'_score_covariance',None)   # the lifted covariance of the filter's constant S, computed once
        if cached is None or cached[0] is not selected_covariance:
            score=matrix(selected_covariance)
            cached=self._score_covariance=(selected_covariance,score,mm(mm(self._score_liftq,score),transpose(self._score_liftq)))
        score_covariance=cached[1];covariance=cached[2]
        if any(abs(v)>a for v,a in zip(mismatch,allowance)):
            energy=math.inf
        else:
            inv=positive_inverse(score_covariance) if inverse is None else inverse
            energy=sum(a*b for a,b in zip(reduced,mv(inv,reduced)))
        return dict(residual=residual,covariance=covariance,energy=energy,
                    support_residual=mismatch,arithmetic_allowance=allowance)
