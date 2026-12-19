// The controller network (clarity/native_step/__init__.py); fixed text, no model constants.
#include <cmath>
#include <cstdint>
#include <vector>

// The controller network: core.MLP (tanh hidden layers, linear output, weights [out, in]) and
// GaussianActorCritic's deterministic mean (mean_transform, mean_scale) in binary32.
struct Policy{std::vector<int> sizes;std::vector<std::vector<float>> w,b;int transform;float scale;std::vector<float> anchor;};
static void mlp(const Policy*p,const float*x,float*out){
 std::vector<float> a(x,x+p->sizes[0]),z;
 int layers=(int)p->sizes.size()-1;
 for(int l=0;l<layers;l++){
  int n=p->sizes[l],m=p->sizes[l+1];z.assign(m,0.f);
  for(int j=0;j<m;j++){float acc=0.f;for(int k=0;k<n;k++)acc+=a[k]*p->w[l][(size_t)j*n+k];float v=acc+p->b[l][j];z[j]=l<layers-1?std::tanh(v):v;}
  a.swap(z);
 }
 for(int j=0;j<p->sizes.back();j++)out[j]=a[j];
}
extern "C" Policy*policy_create(int count,const int*sizes,const float*const*w,const float*const*b,int transform,float scale,const float*anchor){
 Policy*p=new Policy();p->sizes.assign(sizes,sizes+count);p->transform=transform;p->scale=scale;
 for(int l=0;l+1<count;l++){p->w.emplace_back(w[l],w[l]+(size_t)sizes[l]*sizes[l+1]);p->b.emplace_back(b[l],b[l]+sizes[l+1]);}
 if(anchor)p->anchor.assign(anchor,anchor+(size_t)sizes[0]*sizes[0]);
 return p;
}
extern "C" void policy_destroy(Policy*p){delete p;}
extern "C" int policy_forward(const Policy*p,const float*obs,float*mean){
 int n=p->sizes[0],m=p->sizes.back();
 for(int k=0;k<n;k++)if(!std::isfinite(obs[k]))return 1;
 std::vector<float> raw(m),ref(m);mlp(p,obs,raw.data());
 if(p->transform==1)for(int j=0;j<m;j++)raw[j]=std::tanh(raw[j]);
 if(p->transform==2){
  std::vector<float> x(n);for(int i=0;i<n;i++){float acc=0.f;for(int k=0;k<n;k++)acc+=obs[k]*p->anchor[(size_t)i*n+k];x[i]=acc;}
  mlp(p,x.data(),ref.data());for(int j=0;j<m;j++)raw[j]=raw[j]-ref[j];
 }
 for(int j=0;j<m;j++)mean[j]=p->scale*raw[j];
 return 0;
}
