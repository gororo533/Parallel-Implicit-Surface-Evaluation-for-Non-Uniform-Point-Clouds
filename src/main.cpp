#include "imls.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <filesystem>
#include <climits>
#include <numeric>
#include <sstream>
#include <stdexcept>
using namespace imls;
namespace fs=std::filesystem;
template<class T> std::vector<T> read_bin(const std::string& path) {
  std::ifstream f(path,std::ios::binary|std::ios::ate);
  if(!f)throw std::runtime_error("cannot open "+path);
  auto n=f.tellg();
  if(n<=0||size_t(n)%sizeof(T)||size_t(n)/sizeof(T)>INT_MAX)throw std::runtime_error("empty, oversized or malformed binary: "+path);
  std::vector<T> v(size_t(n)/sizeof(T));f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n);
  if(!f)throw std::runtime_error("read failure "+path);
  return v;
}
template<class T> void write_bin(const std::string& path,const std::vector<T>& v) {
  std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),std::streamsize(v.size()*sizeof(T)));
  if(!f)throw std::runtime_error("write failure "+path);
}
std::string quote(const std::string& s) {
  std::string t="\"";for(unsigned char c:s) {
    if(c=='"'||c=='\\'){t+='\\';t+=char(c);}else if(c<32){std::ostringstream o;o<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<int(c);t+=o.str();}else t+=char(c);
  }return t+'"';
}
double quantile(std::vector<double> v,double p) {
  if(v.empty())return 0;
  std::sort(v.begin(),v.end());double x=(v.size()-1)*p;size_t k=size_t(x);return v[k]+(v[std::min(k+1,v.size()-1)]-v[k])*(x-k);
}
std::string stats(const std::vector<double>& v) {
  double mean=std::accumulate(v.begin(),v.end(),0.)/std::max(size_t(1),v.size()),var=0;
  for(auto x:v)var+=(x-mean)*(x-mean);
  std::ostringstream s;s<<std::setprecision(12)<<"{\"median\":"<<quantile(v,.5)<<",\"p95\":"<<quantile(v,.95)<<",\"mean\":"<<mean<<",\"std\":"<<std::sqrt(var/std::max(size_t(1),v.size()))<<",\"samples\":[";
  for(size_t i=0;i<v.size();++i){if(i)s<<',';s<<v[i];}return s.str()+"]}";
}
template<class T> std::string json_matrix(const std::vector<std::vector<T>>& m) {
  std::ostringstream s;s<<std::setprecision(12)<<'[';
  for(size_t i=0;i<m.size();++i){if(i)s<<',';s<<'[';for(size_t j=0;j<m[i].size();++j){if(j)s<<',';s<<m[i][j];}s<<']';}
  return s.str()+"]";
}
// Per repetition: max/mean of thread busy time and of candidate tests; idle = 1 - mean/max busy. Reported: median.
std::string thread_profile_json(const Output& r) {
  if(r.thread_busy_ms.empty())return "null";
  std::vector<double> time_ratio,work_ratio,idle;
  for(size_t k=0;k<r.thread_busy_ms.size();++k) {
    const auto& b=r.thread_busy_ms[k];const auto& c=r.thread_candidates[k];
    double bmax=*std::max_element(b.begin(),b.end()),bmean=std::accumulate(b.begin(),b.end(),0.)/b.size();
    double cmax=double(*std::max_element(c.begin(),c.end())),cmean=double(std::accumulate(c.begin(),c.end(),0LL))/c.size();
    time_ratio.push_back(bmean>0?bmax/bmean:1);work_ratio.push_back(cmean>0?cmax/cmean:1);idle.push_back(bmax>0?1-bmean/bmax:0);
  }
  std::ostringstream s;s<<std::setprecision(12)<<"{\"busy_ms\":"<<json_matrix(r.thread_busy_ms)<<",\"queries\":"<<json_matrix(r.thread_queries)
   <<",\"candidates\":"<<json_matrix(r.thread_candidates)<<",\"time_max_over_mean\":"<<quantile(time_ratio,.5)
   <<",\"work_max_over_mean\":"<<quantile(work_ratio,.5)<<",\"idle_fraction\":"<<quantile(idle,.5)
   <<",\"work_unit\":\"original 27-cell candidate count c(x)\"}";
  return s.str();
}
int integer(const std::string& s) {size_t n;int x=std::stoi(s,&n);if(n!=s.size())throw std::runtime_error("invalid integer "+s);return x;}
float real(const std::string& s) {size_t n;float x=std::stof(s,&n);if(n!=s.size()||!std::isfinite(x))throw std::runtime_error("invalid real "+s);return x;}
void help() {
  std::cout<<"Usage: imls_bench --points P.bin --queries Q.bin [options]\n"
    "--mode serial|omp-static|omp-dynamic|omp-guided|omp-cost|cuda|cuda-warp|cuda-binned|cuda-adaptive|cuda-multi|cuda-cell\n"
    "--radius .08 --sigma .04 --min-neighbors 1 --eps 1e-8\n"
    "--threads 8 --chunk 16 --block 256 --bin-low 64 --bin-high 256 --warp-threshold 256\n"
    "--warmup 3 --repeat 15 --check --atol 2e-5 --rtol 2e-4 --max-cells 20000000\n"
    "--device 0 --profile-stages (separate GPU scheduling instrumentation pass; cuda-binned/adaptive/multi/cell)\n"
    "--profile-threads (separate OpenMP pass: per-thread busy time, queries and candidate tests)\n"
    "--gpu-layout sorted|indexed|soa|soa4|indexed-soa (CUDA point layout: CSR-ordered AoS copy, original points[ids[j]],\n"
    "  CSR-ordered SoA, CSR-ordered float4 pairs, or six input-order arrays indexed by original point ID)\n"
    "--gpu-order input|cell (CUDA: evaluate queries in input order, or counting-sorted by grid cell; not cuda-cell)\n"
    "--cell-stage shuffle|shared (cuda-cell: share candidates by warp shuffles or a shared-memory tile)\n"
    "--cell-chunk 0 (cuda-cell: split a cell into work items of at most N queries; 0 = one warp per cell)\n"
    "--gpu-streams multi|single (cuda-binned/adaptive/multi: one stream per class, or all classes on one stream)\n"
    "--lane-work 32 --block-threshold 8192 (cuda-multi: candidates per lane; c(x) served by a whole block)\n"
    "CPU ablation: --grid uniform|adaptive --kernel scalar|soa|simd --order input|morton\n"
    "  --subdiv-target 32 (points per sub-cell) --subdiv-max 4 --subdiv-fixed 0 (s>0 forces s for every cell)\n"
    "  --skip-empty none|cell (cell: queries with no point in their 27 cells are written invalid without a search)\n"
    "--cost-overhead 16 (omp-cost: per-query work added to c(x) when splitting by estimated work, >= 1)\n"
    "--out results/run  (writes _field.bin, _valid.bin, _cost.bin, _metrics.json)\n"
    "--features (build capabilities); --device-info (GPU runtime readiness); --version; --help\n";
}
Options parse(int argc,char**argv) {
  Options o;for(int i=1;i<argc;++i) {
    std::string k=argv[i];if(k=="--check"){o.check=true;continue;}
    if(k=="--profile-stages"){o.profile_stages=true;continue;}
    if(k=="--profile-threads"){o.profile_threads=true;continue;}
    if(i+1==argc)throw std::runtime_error("missing value for "+k);
    std::string v=argv[++i];
    if(k=="--points")o.points=v;else if(k=="--queries")o.queries=v;else if(k=="--mode")o.mode=v;else if(k=="--out")o.out=v;
    else if(k=="--radius")o.radius=real(v);else if(k=="--sigma")o.sigma=real(v);else if(k=="--eps")o.eps=real(v);
    else if(k=="--atol")o.atol=real(v);else if(k=="--rtol")o.rtol=real(v);else if(k=="--threads")o.threads=integer(v);
    else if(k=="--chunk")o.chunk=integer(v);else if(k=="--block")o.block=integer(v);else if(k=="--repeat")o.repeat=integer(v);
    else if(k=="--warmup")o.warmup=integer(v);else if(k=="--bin-low")o.bin_low=integer(v);else if(k=="--bin-high")o.bin_high=integer(v);
    else if(k=="--warp-threshold")o.warp_threshold=integer(v);else if(k=="--min-neighbors")o.min_neighbors=integer(v);
    else if(k=="--device")o.device=integer(v);else if(k=="--gpu-layout")o.gpu_layout=v;
    else if(k=="--gpu-order")o.gpu_order=v;else if(k=="--cell-stage")o.cell_stage=v;else if(k=="--cell-chunk")o.cell_chunk=integer(v);
    else if(k=="--gpu-streams")o.gpu_streams=v;else if(k=="--lane-work")o.lane_work=integer(v);
    else if(k=="--block-threshold")o.block_threshold=integer(v);
    else if(k=="--max-cells")o.max_cells=integer(v);
    else if(k=="--grid")o.grid=v;else if(k=="--kernel")o.kernel=v;else if(k=="--order")o.order=v;
    else if(k=="--subdiv-target")o.subdiv_target=real(v);else if(k=="--subdiv-max")o.subdiv_max=integer(v);
    else if(k=="--subdiv-fixed")o.subdiv_fixed=integer(v);else if(k=="--skip-empty")o.skip_empty=v;
    else if(k=="--cost-overhead")o.cost_overhead=integer(v);else throw std::runtime_error("unknown option "+k);
  }
  std::vector<std::string> modes={"serial","omp-static","omp-dynamic","omp-guided","omp-cost",
                                  "cuda","cuda-warp","cuda-binned","cuda-adaptive","cuda-multi","cuda-cell"};
  if(std::find(modes.begin(),modes.end(),o.mode)==modes.end())throw std::runtime_error("unknown mode");
  if(o.points.empty()||o.queries.empty()||o.out.empty()||o.radius<=0||o.sigma<=0||o.eps<0||o.atol<0||o.rtol<0||o.threads<1||o.chunk<1||o.repeat<1||o.warmup<0||o.min_neighbors<1||o.max_cells<1||o.bin_low<0||o.bin_high<=o.bin_low||o.warp_threshold<0||o.block<32||o.block>1024||o.block%32||o.device<0)
    throw std::runtime_error("invalid options; see --help");
  if((o.grid!="uniform"&&o.grid!="adaptive")||(o.kernel!="scalar"&&o.kernel!="soa"&&o.kernel!="simd")||(o.order!="input"&&o.order!="morton")
     ||!(o.subdiv_target>0)||o.subdiv_max<1||o.subdiv_max>16||o.subdiv_fixed<0||o.subdiv_fixed>16)
    throw std::runtime_error("invalid CPU variant options; see --help");
  if(o.mode.rfind("cuda",0)==0&&cpu_variant(o))throw std::runtime_error("--grid/--kernel/--order apply to CPU modes only");
  if(o.cost_overhead<1)throw std::runtime_error("--cost-overhead must be >= 1");
  if(o.skip_empty!="none"&&o.skip_empty!="cell")throw std::runtime_error("invalid --skip-empty; see --help");
  if(o.mode.rfind("cuda",0)==0&&o.skip_empty!="none")throw std::runtime_error("--skip-empty applies to CPU modes only");
  if(o.gpu_layout!="sorted"&&o.gpu_layout!="indexed"&&o.gpu_layout!="soa"&&o.gpu_layout!="soa4"&&o.gpu_layout!="indexed-soa")
    throw std::runtime_error("invalid --gpu-layout; see --help");
  if(o.gpu_order!="input"&&o.gpu_order!="cell")throw std::runtime_error("invalid --gpu-order; see --help");
  if(o.cell_stage!="shuffle"&&o.cell_stage!="shared")throw std::runtime_error("invalid --cell-stage; see --help");
  if(o.mode.rfind("cuda",0)!=0&&(o.gpu_order!="input"||o.cell_stage!="shuffle"))throw std::runtime_error("--gpu-order/--cell-stage apply to CUDA modes only");
  if(o.mode=="cuda-cell"&&o.gpu_order!="input")throw std::runtime_error("--gpu-order cell does not apply to cuda-cell (it already groups queries by cell)");
  if(o.mode!="cuda-cell"&&(o.cell_stage!="shuffle"||o.cell_chunk!=0))throw std::runtime_error("--cell-stage/--cell-chunk apply to cuda-cell only");
  if(o.cell_chunk<0)throw std::runtime_error("--cell-chunk must be >= 0");
  if(o.mode.rfind("cuda",0)!=0&&o.gpu_layout!="sorted")throw std::runtime_error("--gpu-layout applies to CUDA modes only");
  if(o.gpu_streams!="multi"&&o.gpu_streams!="single")throw std::runtime_error("invalid --gpu-streams; see --help");
  if(o.lane_work<1||o.block_threshold<1)throw std::runtime_error("--lane-work and --block-threshold must be positive");
  if(o.mode.rfind("cuda",0)!=0&&(o.gpu_streams!="multi"||o.lane_work!=32||o.block_threshold!=8192))
    throw std::runtime_error("--gpu-streams/--lane-work/--block-threshold apply to CUDA modes only");
  if(!std::isfinite(o.radius*o.radius)||o.radius*o.radius==0||!std::isfinite(1.f/(2*o.sigma*o.sigma))||1.f/(2*o.sigma*o.sigma)==0)
    throw std::runtime_error("radius/sigma outside usable float32 range");
  return o;
}
int main(int argc,char**argv) {
try {
  if(argc==1){help();return 0;}
  if(argc==2&&std::string(argv[1])=="--version") {std::cout<<IMLS_VERSION<<'\n';return 0;}
  if(argc==2&&std::string(argv[1])=="--device-info") {
#ifdef IMLS_HAS_CUDA
    std::cout<<device_info()<<'\n';return 0;
#else
    throw std::runtime_error("CUDA backend not built; use preset rtx2080ti-release (or rtx5070ti-release / cuda-release)");
#endif
  }
  for(int i=1;i<argc;++i)if(std::string(argv[i])=="--help"){help();return 0;}
  if(argc==2&&std::string(argv[1])=="--features") {
#ifdef IMLS_HAS_CUDA
    std::cout<<"{\"cuda\":true,\"openmp\":true}\n";
#else
    std::cout<<"{\"cuda\":false,\"openmp\":true}\n";
#endif
    return 0;
  }
  const uint16_t endian=1;if(*reinterpret_cast<const uint8_t*>(&endian)!=1)throw std::runtime_error("little-endian host required");
  Options o=parse(argc,argv);bool gpu=o.mode.rfind("cuda",0)==0;
#ifndef IMLS_HAS_CUDA
  if(gpu)throw std::runtime_error("CUDA backend not built; configure -DIMLS_CUDA=ON");
#endif
  auto program=Clock::now(),t=Clock::now();
  auto points=read_bin<Point>(o.points);auto queries=read_bin<Query>(o.queries);
  for(auto p:points){float a[6]={p.x,p.y,p.z,p.nx,p.ny,p.nz};for(float x:a)if(!std::isfinite(x))throw std::runtime_error("nonfinite point/normal");
    double norm=std::sqrt(double(p.nx)*p.nx+double(p.ny)*p.ny+double(p.nz)*p.nz);
    if(std::abs(norm-1)>1e-3)throw std::runtime_error("normals must be unit length; normalize input normals before evaluation");}
  for(auto q:queries)if(!std::isfinite(q.x)||!std::isfinite(q.y)||!std::isfinite(q.z))throw std::runtime_error("nonfinite query");
  double input_ms=elapsed(t);t=Clock::now();auto grid=build_grid(points,o);double index_ms=elapsed(t);
  Output r;
#ifdef IMLS_HAS_CUDA
  if(gpu)r=run_cuda(points,queries,grid,o);else
#endif
  r=run_cpu(points,queries,grid,o);
  double measured_run_ms=elapsed(program); // includes repetitions and warmup; not a single-pass latency
  t=Clock::now();std::vector<int> costs(queries.size());
  for(size_t i=0;i<queries.size();++i)costs[i]=cost_one(grid.offsets.data(),queries[i],grid.p);
  std::vector<int> base_costs;
  // A CPU variant reports the candidates it actually tested; the original-grid c(x) is kept separately.
  if(!r.variant_costs.empty()){base_costs=costs;costs=r.variant_costs;}
  if(!r.costs.empty()&&r.costs!=costs)throw std::runtime_error("GPU/CPU query cost mismatch");
  double diagnostic_ms=elapsed(t);
  bool ok=true;int mask_mismatch=0,value_fail=0,compared=0;double squared=0,max_abs=0;
  if(o.check)for(size_t i=0;i<queries.size();++i) {
    float f;uint8_t v;eval_one(points.data(),grid.offsets.data(),grid.ids.data(),queries[i],grid.p,f,v);
    if(v!=r.valid[i])++mask_mismatch;
    if(v&&r.valid[i]) {double e=std::abs(double(f)-r.field[i]);++compared;squared+=e*e;max_abs=std::max(max_abs,e);
      if(!std::isfinite(r.field[i])||e>o.atol+o.rtol*std::abs(f))++value_fail;}
    if(!r.valid[i]&&r.field[i]!=0)++value_fail;
  }
  ok=mask_mismatch==0&&value_fail==0;
  std::vector<double> c(costs.begin(),costs.end());double cm=std::accumulate(c.begin(),c.end(),0.)/c.size(),cv=0;
  for(double x:c)cv+=(x-cm)*(x-cm);
  cv=cm?std::sqrt(cv/c.size())/cm:0;
  int valid=int(std::count(r.valid.begin(),r.valid.end(),uint8_t(1)));
  fs::path parent=fs::path(o.out).parent_path();if(!parent.empty())fs::create_directories(parent);
  write_bin(o.out+"_field.bin",r.field);write_bin(o.out+"_valid.bin",r.valid);write_bin(o.out+"_cost.bin",costs);
  if(!r.exec_order.empty())write_bin(o.out+"_order.bin",r.exec_order);
  long long base_total=0;for(int x:base_costs)base_total+=x;
  std::ofstream j(o.out+"_metrics.json");j<<std::setprecision(12);
  j<<"{\n\"schema_version\":2,\"software_version\":"<<quote(IMLS_VERSION)<<",\n\"mode\":"<<quote(o.mode)<<",\"points_path\":"<<quote(o.points)<<",\"queries_path\":"<<quote(o.queries)
   <<",\"n_points\":"<<points.size()<<",\"n_queries\":"<<queries.size()<<",\"valid_count\":"<<valid<<",\"valid_ratio\":"<<double(valid)/queries.size()
   <<",\n\"parameters\":{\"radius\":"<<o.radius<<",\"sigma\":"<<o.sigma<<",\"eps\":"<<o.eps<<",\"min_neighbors\":"<<o.min_neighbors
   <<",\"threads_requested\":"<<o.threads<<",\"threads_actual\":"<<r.actual_threads<<",\"chunk\":"<<o.chunk<<",\"cost_overhead\":"<<o.cost_overhead<<",\"block\":"<<o.block
   <<",\"bin_low\":"<<o.bin_low<<",\"bin_high\":"<<o.bin_high<<",\"warp_threshold\":"<<o.warp_threshold<<",\"repeat\":"<<o.repeat<<",\"warmup\":"<<o.warmup<<",\"device_index\":"<<o.device<<",\"gpu_layout\":"<<quote(gpu?o.gpu_layout:"n/a")
   <<",\"gpu_order\":"<<quote(gpu?o.gpu_order:"n/a")<<",\"cell_stage\":"<<quote(o.mode=="cuda-cell"?o.cell_stage:"n/a")<<",\"cell_chunk\":"<<o.cell_chunk<<",\"gpu_streams\":"<<quote(gpu?o.gpu_streams:"n/a")<<",\"lane_work\":"<<o.lane_work<<",\"block_threshold\":"<<o.block_threshold<<"},"
   <<"\n\"cpu_variant\":{\"active\":"<<(cpu_variant(o)?"true":"false")<<",\"grid\":"<<quote(o.grid)<<",\"kernel\":"<<quote(o.kernel)<<",\"order\":"<<quote(o.order)
   <<",\"subdiv_target\":"<<o.subdiv_target<<",\"subdiv_max\":"<<o.subdiv_max<<",\"subdiv_fixed\":"<<o.subdiv_fixed
   <<",\"cost_semantics\":"<<quote(r.variant_costs.empty()?"original 27-cell candidates":"candidates tested by this variant")
   <<",\"candidates_total\":"<<r.diag.candidates<<",\"original_candidates_total\":"<<base_total<<",\"ranges_total\":"<<r.diag.ranges
   <<",\"culled_total\":"<<r.diag.culled<<",\"subdivided_cells\":"<<r.diag.subdivided_cells<<",\"subcells\":"<<r.diag.subcells
   <<",\"subdivided_point_fraction\":"<<r.diag.subdivided_point_fraction<<",\"skip_empty\":"<<quote(o.skip_empty)
   <<",\"skipped_queries\":"<<r.skip_skipped_queries<<",\"skip_table_ms\":"<<r.skip_table_ms<<"},"
   <<"\n\"grid\":{\"dims\":["<<grid.p.nx<<','<<grid.p.ny<<','<<grid.p.nz<<"],\"cells\":"<<grid.offsets.size()-1<<",\"bytes\":"<<(grid.offsets.size()+grid.ids.size())*sizeof(int)<<"},"
   <<"\n\"device\":"<<quote(r.device)<<",\"cuda_runtime\":"<<r.runtime_version<<",\"cuda_driver\":"<<r.driver_version<<",\"sm_count\":"<<r.sm_count<<",\"compute_major\":"<<r.compute_major<<",\"compute_minor\":"<<r.compute_minor
   <<",\n\"timing_ms\":{\"input\":"<<input_ms<<",\"index\":"<<index_ms<<",\"context\":"<<r.context_ms<<",\"allocation\":"<<r.allocation_ms
   <<",\"structure\":"<<r.structure_ms<<",\"order\":"<<r.order_ms<<",\"h2d\":"<<r.h2d_ms<<",\"d2h\":"<<r.d2h_ms<<",\"backend_wall_all_repeats\":"<<r.backend_wall_ms<<",\"measured_run_all_repeats\":"<<measured_run_ms
   <<",\"diagnostic_cost_outside_timing\":"<<diagnostic_ms<<",\"estimate\":"<<stats(r.estimate)<<",\"group\":"<<stats(r.group)<<",\"evaluate\":"<<stats(r.evaluate)<<",\"reorder\":"<<stats(r.reorder)<<",\"core\":"<<stats(r.core)
   <<",\"single_pass_model_excluding_io_context_mesh\":"<<index_ms+r.structure_ms+r.order_ms+r.allocation_ms+r.h2d_ms+r.d2h_ms+quantile(r.core,.5)<<"},"
   <<"\n\"component_profile\":{\"separate_instrumented_pass\":true,\"requested\":"<<(o.profile_stages?"true":"false")
   <<",\"collected\":"<<(r.histogram_ms.empty()?"false":"true")<<",\"applies_to\":\"cuda-binned, cuda-adaptive, cuda-multi, cuda-cell (histogram=cell count, prefix=scan, compaction=cell scatter)\""
   <<",\"histogram_reset_and_count_ms\":"<<stats(r.histogram_ms)<<",\"prefix_ms\":"<<stats(r.prefix_ms)<<",\"query_compaction_ms\":"<<stats(r.compaction_ms)<<",\"host_dispatch_enqueue_ms\":"<<stats(r.dispatch_host_ms)
   <<",\"result_scatter\":\"fused original-ID stores in evaluation; no separate scatter kernel\"},"
   <<"\n\"thread_profile\":"<<thread_profile_json(r)<<","
   <<"\n\"cell_profile\":"<<(o.mode=="cuda-cell"?"{\"active_cells\":"+std::to_string(r.active_cells)+",\"mean_queries_per_cell\":"
       +std::to_string(r.active_cells?double(queries.size())/r.active_cells:0.)+"}":std::string("null"))<<","
   <<"\n\"cost\":{\"mean\":"<<cm<<",\"cv\":"<<cv<<",\"p50\":"<<quantile(c,.5)<<",\"p90\":"<<quantile(c,.9)<<",\"p99\":"<<quantile(c,.99)<<",\"max\":"<<*std::max_element(c.begin(),c.end())<<"},"
   <<"\n\"correctness\":{\"checked\":"<<(o.check?"true":"false")<<",\"passed\":"<<(o.check?(ok?"true":"false"):"null")<<",\"mask_mismatches\":"<<mask_mismatch
   <<",\"value_failures\":"<<value_fail<<",\"compared\":"<<compared<<",\"rmse\":"<<std::sqrt(squared/std::max(1,compared))<<",\"max_abs\":"<<max_abs<<",\"atol\":"<<o.atol<<",\"rtol\":"<<o.rtol<<"},\n\"bin_counts\":[";
  for(size_t i=0;i<r.bin_counts.size();++i){if(i)j<<',';j<<r.bin_counts[i];}j<<"]\n}\n";
  if(!j)throw std::runtime_error("metrics write failed");
  std::cout<<"mode="<<o.mode<<" core_median_ms="<<quantile(r.core,.5)<<" eval_median_ms="<<quantile(r.evaluate,.5)<<" valid="<<valid<<'/'<<queries.size()<<" check="<<(o.check?(ok?"PASS":"FAIL"):"not_requested")<<'\n';
  return ok?0:3;
} catch(const std::exception& e) {std::cerr<<"error: "<<e.what()<<'\n';return 1;}
}
