#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <vector>
#include "motor_source.h"
struct Table {
 uint64_t n,nf,cells,functions,count,ne[3];bool global;
 std::vector<double> edges[3],rows,crows;   // crows: each cell's rows contiguous, in offsets/indices order
 std::vector<uint64_t> offsets;
 std::vector<uint32_t> indices;
 explicit Table(const char*path){
  std::ifstream in(path,std::ios::binary);uint64_t h[9];in.read((char*)h,sizeof(h));
  if(!in||h[0]!=0x434c415249545933ULL)throw 1;
  n=h[1];global=h[2]&256;nf=h[2]&255;cells=h[3];functions=h[4];count=h[5];
  if(n<2||n>3||nf<n||nf>6||cells>10000000||functions>100000000)throw 1;
  for(int j=0;j<3;j++){ne[j]=h[6+j];edges[j].resize(ne[j]);in.read((char*)edges[j].data(),8*ne[j]);}
  offsets.resize(cells+1);indices.resize(count);rows.resize(functions*(nf+2));
  in.read((char*)offsets.data(),8*(cells+1));in.read((char*)indices.data(),4*count);in.read((char*)rows.data(),8*rows.size());
  if(!in||offsets.back()!=count)throw 1;
  crows.resize(count*(nf+2));
  for(uint64_t i=0;i<count;i++){if(indices[i]>=functions)throw 1;std::copy_n(&rows[(uint64_t)indices[i]*(nf+2)],nf+2,&crows[i*(nf+2)]);}
 }
 int cell(const double*x,uint64_t&key)const{
  key=0;for(unsigned j=0;j<n;j++){
   if(!std::isfinite(x[j])||x[j]<edges[j].front()||x[j]>edges[j].back())return 2;
   size_t k=std::upper_bound(edges[j].begin(),edges[j].end(),x[j])-edges[j].begin()-1;
   k=std::min(k,edges[j].size()-2);key=key*(edges[j].size()-1)+k;
  }return 0;
 }
 int at(const double*x,uint64_t key,double*out,bool all=false)const{
  double feature[6]={x[0],x[1],n==3?x[2]:x[0]*x[1],0.,0.,0.};
  if(global||nf==2*n)for(unsigned j=0;j<n;j++)feature[n+j]=std::abs(x[j]);
  double lo=-INFINITY,hi=INFINITY;
  for(uint64_t i=all?0:offsets[key];i<(all?functions:offsets[key+1]);i++){
   const double*r=all?&rows[i*(nf+2)]:&crows[i*(nf+2)];double v=r[1];
   for(unsigned j=0;j<nf;j++)v+=r[2+j]*feature[j];
   if(r[0]==0.)lo=std::max(lo,v);else if(r[0]==1.)hi=std::min(hi,v);else if(v<0.)return 1;
  }
  out[0]=lo;out[1]=hi;return lo<=hi?0:1;
 }
 int point(const double*x,double*out)const{uint64_t k;int rc=cell(x,k);if(!rc)return at(x,k,out);if(global){for(unsigned j=0;j<n;j++)if(!std::isfinite(x[j]))return 2;return at(x,0,out,true);}return rc;}

 // Every row of cell key at the 2^NN corners of the sub-box [a, c] (FF: the feature count nf, or 0 for
 // nf read at run time): each corner's value is at()'s
 // (r[1], then + r[2+j] f_j in feature order), each row read once; each corner's lower and upper
 // ends are reduced in row order, as at() does, and the corners in corner order, as box() does.
 // max and min are applied in the same order to the same values, so out and the refusals are
 // box()'s, bit for bit.
 template<unsigned NN,unsigned FF> int corners(const double*a,const double*c,uint64_t key,double*out)const{
  constexpr unsigned CN=1u<<NN;double f[CN][6],lo[CN],hi[CN];
  for(unsigned q=0;q<CN;q++){
   double p[3]={(q&1)?c[0]:a[0],(q&2)?c[1]:a[1],NN==3?((q&4)?c[2]:a[2]):0.};
   f[q][0]=p[0];f[q][1]=p[1];f[q][2]=NN==3?p[2]:p[0]*p[1];f[q][3]=0.;f[q][4]=0.;f[q][5]=0.;
   if(global||nf==2*n)for(unsigned j=0;j<NN;j++)f[q][NN+j]=std::abs(p[j]);
   lo[q]=-INFINITY;hi[q]=INFINITY;
  }
  const unsigned F=FF?FF:(unsigned)nf;   // FF: nf known when compiled (the dispatch below), else 0
  for(uint64_t i=offsets[key];i<offsets[key+1];i++){
   const double*r=&crows[i*(nf+2)];double v[CN];
   for(unsigned q=0;q<CN;q++)v[q]=r[1];
   for(unsigned j=0;j<F;j++){const double w=r[2+j];for(unsigned q=0;q<CN;q++)v[q]+=w*f[q][j];}
   if(r[0]==0.){for(unsigned q=0;q<CN;q++)lo[q]=std::max(lo[q],v[q]);}
   else if(r[0]==1.){for(unsigned q=0;q<CN;q++)hi[q]=std::min(hi[q],v[q]);}
   else{for(unsigned q=0;q<CN;q++)if(v[q]<0.)return 1;}
  }
  for(unsigned q=0;q<CN;q++){if(!(lo[q]<=hi[q]))return 1;out[0]=std::max(out[0],lo[q]);out[1]=std::min(out[1],hi[q]);}
  return 0;
 }
 int box(const double*b,const double*x,double*out)const{
  bool point_box=true;for(unsigned j=0;j<n;j++){
   if(!std::isfinite(b[2*j])||!std::isfinite(b[2*j+1])||b[2*j]>x[j]||b[2*j+1]<x[j])return 2;
   point_box &= b[2*j]==b[2*j+1];
  }
  if(point_box)return point(x,out);
  if(global){
   out[0]=-INFINITY;out[1]=INFINITY;
   for(unsigned corner=0;corner<(1u<<n);corner++){
    double p[3]={b[(corner&1)],b[2+((corner>>1)&1)],n==3?b[4+((corner>>2)&1)]:0.},v[2];
    int rc=point(p,v);if(rc)return rc;out[0]=std::max(out[0],v[0]);out[1]=std::min(out[1],v[1]);
   }return out[0]<=out[1]?0:1;
  }
  // the knots: each dimension's box ends and the edges strictly inside, on the stack (the general
  // path below when a dimension has more than KMAX - 2 inside edges)
  constexpr size_t KMAX=64;double kn[3][KMAX];size_t kc[3];int64_t first[3];bool fits=true;
  for(unsigned j=0;j<n;j++){
   if(b[2*j]<edges[j].front()||b[2*j+1]>edges[j].back())return 2;
   auto f=std::upper_bound(edges[j].begin(),edges[j].end(),b[2*j]),l=std::lower_bound(f,edges[j].end(),b[2*j+1]);
   first[j]=f-edges[j].begin();size_t m=(size_t)(l-f);if(m+2>KMAX){fits=false;break;}
   kn[j][0]=b[2*j];std::copy(f,l,&kn[j][1]);kn[j][m+1]=b[2*j+1];kc[j]=m+2;
  }
  if(!fits)return box_general(b,out);
  if(n==2){kn[2][0]=kn[2][1]=0.;kc[2]=2;first[2]=0;}
  out[0]=-INFINITY;out[1]=INFINITY;
  for(size_t i=0;i+1<kc[0];i++)for(size_t j=0;j+1<kc[1];j++)for(size_t k=0;k+1<kc[2];k++){
   const double a[3]={kn[0][i],kn[1][j],kn[2][k]},c[3]={kn[0][i+1],kn[1][j+1],kn[2][k+1]};
   const size_t at_[3]={i,j,k};
   // the cell of the sub-box's middle: cell()'s, from the knot's position when the middle lies in
   // that cell (e[k] <= middle < e[k+1], or the last cell at the domain's end), else cell() itself
   double middle[3]={(a[0]+c[0])/2,(a[1]+c[1])/2,(a[2]+c[2])/2};
   uint64_t key=0;bool direct=true;
   for(unsigned d=0;d<n&&direct;d++){
    const std::vector<double>&e=edges[d];int64_t last=(int64_t)e.size()-2;
    int64_t kk=std::min<int64_t>(first[d]-1+(int64_t)at_[d],last);
    if(kk<0||!(e[kk]<=middle[d]&&(middle[d]<e[kk+1]||(kk==last&&middle[d]==e[kk+1]))))direct=false;
    else key=key*(e.size()-1)+(uint64_t)kk;
   }
   if(!direct){int rc=cell(middle,key);if(rc)return rc;}
   int rc=n==3?(nf==6?corners<3,6>(a,c,key,out):corners<3,0>(a,c,key,out)):(nf==4?corners<2,4>(a,c,key,out):nf==3?corners<2,3>(a,c,key,out):nf==2?corners<2,2>(a,c,key,out):corners<2,0>(a,c,key,out));if(rc)return rc;
  }
  return out[0]<=out[1]?0:1;
 }
 // box() with the thread-local knot lists (any number of inside edges)
 int box_general(const double*b,double*out)const{
  static thread_local std::vector<double> knots[3];
  // reused: no allocation once grown
  for(unsigned j=0;j<n;j++){
   if(b[2*j]<edges[j].front()||b[2*j+1]>edges[j].back())return 2;
   knots[j].clear();knots[j].push_back(b[2*j]);
   // the edges e with b[2j] < e < b[2j+1] (edges ascending): a binary search, not a scan
   auto first=std::upper_bound(edges[j].begin(),edges[j].end(),b[2*j]),last=std::lower_bound(first,edges[j].end(),b[2*j+1]);
   knots[j].insert(knots[j].end(),first,last);
   knots[j].push_back(b[2*j+1]);
  }
  if(n==2)knots[2].assign(2,0.);
  out[0]=-INFINITY;out[1]=INFINITY;
  for(size_t i=0;i+1<knots[0].size();i++)for(size_t j=0;j+1<knots[1].size();j++)for(size_t k=0;k+1<knots[2].size();k++){
   double middle[3]={(knots[0][i]+knots[0][i+1])/2,(knots[1][j]+knots[1][j+1])/2,(knots[2][k]+knots[2][k+1])/2};
   uint64_t key;int rc=cell(middle,key);if(rc)return rc;
   for(unsigned corner=0;corner<(1u<<n);corner++){
    double p[3]={knots[0][i+((corner>>0)&1)],knots[1][j+((corner>>1)&1)],knots[2][k+((corner>>2)&1)]},v[2];
    rc=at(p,key,v);if(rc)return rc;out[0]=std::max(out[0],v[0]);out[1]=std::min(out[1],v[1]);
   }
  }return out[0]<=out[1]?0:1;
 }
};
extern "C" void*lookup_create(const char*path){try{return new Table(path);}catch(...){return nullptr;}}
extern "C" int lookup_interval(void*handle,const double*x,const double*box,double*out){try{return box?((Table*)handle)->box(box,x,out):((Table*)handle)->point(x,out);}catch(...){return 2;}}
extern "C" int motor_lookup_select(void*handle,const double*x,double proposal,double*out){
 if(!std::isfinite(proposal)||!motor_region(x[0],x[1]))return 2;
 double limits[2];int rc=((Table*)handle)->point(x,limits);if(rc)return rc;
 double lo=limits[0],hi=limits[1];
 if(lo>-MOTOR_V)lo=std::nextafter(lo+MOTOR_BRIDGE,INFINITY);
 if(hi<MOTOR_V)hi=std::nextafter(hi-MOTOR_BRIDGE,-INFINITY);
 const double predlo=lo,predhi=hi;
 double w=x[0],i=x[1];
 const double base_i=MOTOR_M[2]*w+MOTOR_M[3]*i,slope_i=MOTOR_G[1];
 const double base_z=(MOTOR_M[0]+MOTOR_C*MOTOR_M[2])*w+(MOTOR_M[1]+MOTOR_C*MOTOR_M[3])*i;
 const double slope_z=MOTOR_G[0]+MOTOR_C*MOTOR_G[1];
 lo=std::max({lo,-MOTOR_V,(-MOTOR_I-base_i)/slope_i,(-MOTOR_Z-base_z)/slope_z});
 hi=std::min({hi,MOTOR_V,(MOTOR_I-base_i)/slope_i,(MOTOR_Z-base_z)/slope_z});
 if(lo>hi)return 1;
 double inset=std::min(1e-7,(hi-lo)/4),v=std::min(std::max(proposal*MOTOR_V,lo+inset),hi-inset);
 for(double candidate:{v,(lo+hi)/2,MOTOR_FA*w+MOTOR_FB*i}){
  double action=std::min(std::max(candidate/MOTOR_V,-1.),1.),end[3];source_transition(w,i,action,end);
  double selected=MOTOR_V*action;
  if(source_accepts(end[0],end[1],selected)&&motor_region(end[0],end[1])&&predlo<=selected&&selected<=predhi&&limits[0]<=end[2]&&end[2]<=limits[1]){
   out[0]=action;out[1]=std::abs(action-proposal)>1e-8;out[2]=lo;out[3]=hi;return 0;
  }
 }return 1;
}
