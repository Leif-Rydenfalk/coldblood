// foreman/win-8582 · OpenCL 1.2 transport. No borrowed host memory outlives a call.
#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t U;
enum { MEM=1, PROGRAM, KERNEL, NQ=16, SLOTS=4096 };
typedef struct {
    U id;
    int type;
    union { cl_mem mem; cl_program program; cl_kernel kernel; };
    cl_mem *bound;
    cl_uint argc;
} Object;
typedef struct {
    U id;
    cl_device_id device;
    cl_context ctx;
    cl_command_queue queue;
    int status;
    cl_kernel fill;
    char log[16384];
    Object objects[SLOTS];
} State;
// Slot locks outlive the queue. Closing a queue cannot invalidate a waiting
// submitter's lock, and slow compilation never stalls other devices.
static pthread_mutex_t locks[NQ];
static pthread_once_t once=PTHREAD_ONCE_INIT;
static void init(void) {
    for (unsigned i=0;i<NQ;i++) pthread_mutex_init(&locks[i],NULL);
}
static State *states[NQ];
static _Atomic U gen;
static State *lookup(U q) {
    State *s=states[q%NQ];
    return s && s->id==q ? s : NULL;
}
static Object *get(State *s,U id,int type) {
    Object *o=&s->objects[id%SLOTS];
    return id && o->id==id && (!type || type==o->type) ? o : NULL;
}
static Object *reserve(State *s) {
    for (unsigned i=0;i<SLOTS;i++) if (!s->objects[i].id) return &s->objects[i];
    s->status=CL_OUT_OF_RESOURCES;
    return NULL;
}
static U publish(State *s,Object *o,int type) {
    if (s->status) return 0;
    o->type=type;
    return o->id=(++gen)*SLOTS+(o-s->objects);
}
static void drop(Object *o) {
    if (o->type==MEM) clReleaseMemObject(o->mem);
    if (o->type==PROGRAM) clReleaseProgram(o->program);
    if (o->type==KERNEL) {
        clReleaseKernel(o->kernel);
        for (unsigned i=0;i<o->argc;i++) if(o->bound[i]) clReleaseMemObject(o->bound[i]);
        free(o->bound);
    }
    memset(o,0,sizeof *o);
}
#define RETURN(v) do { U result_=(v); pthread_mutex_unlock(guard); return result_; } while(0)
#define BEGIN(bad) pthread_once(&once,init); pthread_mutex_t *guard=&locks[q%NQ]; pthread_mutex_lock(guard); State *s=lookup(q); if (!s) RETURN(bad)
#define END(v) do { s->status=(v); RETURN(s->status); } while(0)
U cb_open(uint32_t ordinal) {
    cl_platform_id platforms[32];
    cl_uint np=0;
    if (clGetPlatformIDs(32,platforms,&np)) return 0;
    cl_device_id d=NULL;
    for (unsigned i=0;i<np && i<32;i++) {
        cl_device_id devices[64];
        cl_uint n=0;
        if(clGetDeviceIDs(platforms[i],CL_DEVICE_TYPE_GPU,64,devices,&n)) continue;
        if (ordinal<n && ordinal<64) { d=devices[ordinal]; break; }
        if(ordinal<n) return 0;
        ordinal-=n;
    }
    if (!d) return 0;
    pthread_once(&once,init);
    for(unsigned i=0;i<NQ;i++) {
        pthread_mutex_t *guard=&locks[i];
        if(pthread_mutex_trylock(guard)) continue;
        if(states[i]) { pthread_mutex_unlock(guard); continue; }
        State *s=calloc(1,sizeof *s);
        if (!s) RETURN(0);
        s->device=d;
        s->ctx=clCreateContext(NULL,1,&d,NULL,NULL,NULL);
        if(s->ctx) s->queue=clCreateCommandQueue(s->ctx,d,0,NULL);
        if(!s->queue) { if(s->ctx) clReleaseContext(s->ctx); free(s); RETURN(0); }
        states[i]=s;
        s->id=++gen*NQ+i;
        RETURN(s->id);
    }
    return 0;
}
int cb_close(U q) {
    BEGIN(CL_INVALID_CONTEXT);
    int rc=clFinish(s->queue);
    for(unsigned i=0;i<SLOTS;i++) if(s->objects[i].id) drop(&s->objects[i]);
    if(s->fill) clReleaseKernel(s->fill);
    clReleaseCommandQueue(s->queue);
    clReleaseContext(s->ctx);
    states[q%NQ]=NULL;
    free(s);
    RETURN(rc);
}
int cb_status(U q) { BEGIN(CL_INVALID_CONTEXT); RETURN(s->status); }
int cb_finish(U q) { BEGIN(CL_INVALID_CONTEXT); END(clFinish(s->queue)); }
int cb_info(U q,char *dst,size_t n) {
    BEGIN(CL_INVALID_CONTEXT);
    if(!n) END(CL_INVALID_VALUE);
    END(clGetDeviceInfo(s->device,CL_DEVICE_NAME,n,dst,NULL));
}
int cb_log(U q,char *dst,size_t n) {
    BEGIN(CL_INVALID_CONTEXT);
    if(!n) RETURN(CL_INVALID_VALUE);
    size_t len=strlen(s->log);
    if(len>=n) len=n-1;
    memcpy(dst,s->log,len);
    dst[len]=0;
    RETURN(0);
}
int cb_release(U q,U id) {
    BEGIN(CL_INVALID_CONTEXT);
    Object *o=get(s,id,0);
    if(!o) END(CL_INVALID_VALUE);
    drop(o);
    END(0);
}
#define NEW BEGIN(0); Object *o=reserve(s); if(!o) RETURN(0)
U cb_buffer(U q,U bytes) {
    NEW;
    o->mem=clCreateBuffer(s->ctx,CL_MEM_READ_WRITE,bytes,NULL,&s->status);
    RETURN(publish(s,o,MEM));
}
U cb_program(U q,const char *src,size_t n) {
    NEW;
    s->log[0]=0;
    if(!n) { s->status=CL_INVALID_VALUE; RETURN(0); }
    o->program=clCreateProgramWithSource(s->ctx,1,&src,&n,&s->status);
    if(s->status) RETURN(0);
    s->status=clBuildProgram(o->program,1,&s->device,"-cl-std=CL1.2",NULL,NULL);
    size_t len=0;
    clGetProgramBuildInfo(o->program,s->device,CL_PROGRAM_BUILD_LOG,0,NULL,&len);
    if(len && len<=sizeof s->log) clGetProgramBuildInfo(o->program,s->device,CL_PROGRAM_BUILD_LOG,len,s->log,NULL);
    else if(len) strcpy(s->log,"Compiler log exceeds 16 KiB");
    if(s->status) { clReleaseProgram(o->program); RETURN(0); }
    RETURN(publish(s,o,PROGRAM));
}
U cb_kernel(U q,U id,const char *name,size_t n) {
    NEW;
    Object *p=get(s,id,PROGRAM);
    if(!p || !n || n>=256 || memchr(name,0,n)) { s->status=CL_INVALID_VALUE; RETURN(0); }
    char key[256];
    memcpy(key,name,n); key[n]=0;
    o->kernel=clCreateKernel(p->program,key,&s->status);
    if(s->status) RETURN(0);
    s->status=clGetKernelInfo(o->kernel,CL_KERNEL_NUM_ARGS,sizeof o->argc,&o->argc,NULL);
    if(!s->status && o->argc && !(o->bound=calloc(o->argc,sizeof(cl_mem)))) s->status=CL_OUT_OF_HOST_MEMORY;
    if(s->status) { clReleaseKernel(o->kernel); RETURN(0); }
    RETURN(publish(s,o,KERNEL));
}
static int arg(State *s,U k,unsigned i,const void *ptr,size_t n,cl_mem mem) {
    Object *o=get(s,k,KERNEL);
    if(!o) return CL_INVALID_KERNEL;
    if(i>=o->argc) return CL_INVALID_ARG_INDEX;
    int rc=clSetKernelArg(o->kernel,i,n,ptr);
    if(!rc) {
        if(mem) clRetainMemObject(mem);
        if(o->bound[i]) clReleaseMemObject(o->bound[i]);
        o->bound[i]=mem;
    }
    return rc;
}
int cb_bind(U q,U k,unsigned i,U id) {
    BEGIN(CL_INVALID_CONTEXT);
    Object *b=get(s,id,MEM);
    if(!b) END(CL_INVALID_MEM_OBJECT);
    END(arg(s,k,i,&b->mem,sizeof b->mem,b->mem));
}
int cb_value(U q,U k,unsigned i,const void *data,size_t n) {
    BEGIN(CL_INVALID_CONTEXT);
    END(arg(s,k,i,data,n,NULL));
}
int cb_uint(U q,U k,unsigned i,uint32_t v) { return cb_value(q,k,i,&v,sizeof v); }
int cb_float(U q,U k,unsigned i,float v) { return cb_value(q,k,i,&v,sizeof v); }
int cb_local(U q,U k,unsigned i,U n) { return cb_value(q,k,i,NULL,n); }
#define IO(suffix,T) \
int cb_write##suffix(U q,U id,U off,const T *p,size_t n) { \
    BEGIN(CL_INVALID_CONTEXT); Object *b=get(s,id,MEM); if(!b) END(CL_INVALID_MEM_OBJECT); \
    END(clEnqueueWriteBuffer(s->queue,b->mem,CL_TRUE,off,n*sizeof(T),p,0,NULL,NULL)); } \
int cb_read##suffix(U q,U id,U off,T *p,size_t n) { \
    BEGIN(CL_INVALID_CONTEXT); Object *b=get(s,id,MEM); if(!b) END(CL_INVALID_MEM_OBJECT); \
    END(clEnqueueReadBuffer(s->queue,b->mem,CL_TRUE,off,n*sizeof(T),p,0,NULL,NULL)); }
IO(,unsigned char)
IO(_u32,uint32_t)
IO(_f32,float)
int cb_copy(U q,U src,U dst,U a,U b,U bytes) {
    BEGIN(CL_INVALID_CONTEXT);
    Object *x=get(s,src,MEM),*y=get(s,dst,MEM);
    if(!x || !y) END(CL_INVALID_MEM_OBJECT);
    END(clEnqueueCopyBuffer(s->queue,x->mem,y->mem,a,b,bytes,0,NULL,NULL));
}
int cb_fill(U q,U id,uint32_t v,U off,U bytes) {
    BEGIN(CL_INVALID_CONTEXT);
    Object *o=get(s,id,MEM);
    if(!o) END(CL_INVALID_MEM_OBJECT);
#ifdef __APPLE__
    // Apple OpenCL returned corrupt 32-bit patterns on tiny fills. Use a
    // lazily compiled scalar store and keep the operation queue-ordered.
    size_t size=0;
    int rc=clGetMemObjectInfo(o->mem,CL_MEM_SIZE,sizeof size,&size,NULL);
    if(rc) END(rc);
    if(!bytes || (off|bytes)%4 || off>size || bytes>size-off) END(CL_INVALID_VALUE);
    if(!s->fill) {
        const char *code="__kernel void fill32(__global uint *p, ulong offset, uint value)"
                         "{p[offset+get_global_id(0)]=value;}";
        cl_program prog=clCreateProgramWithSource(s->ctx,1,&code,NULL,&rc);
        if(rc) END(rc);
        rc=clBuildProgram(prog,1,&s->device,"",NULL,NULL);
        if(!rc) s->fill=clCreateKernel(prog,"fill32",&rc);
        clReleaseProgram(prog);
        if(rc) END(rc);
    }
    off/=4;
    size_t count=bytes/4;
    rc=clSetKernelArg(s->fill,0,sizeof o->mem,&o->mem);
    if(!rc) rc=clSetKernelArg(s->fill,1,sizeof off,&off);
    if(!rc) rc=clSetKernelArg(s->fill,2,sizeof v,&v);
    if(rc) END(rc);
    END(clEnqueueNDRangeKernel(s->queue,s->fill,1,NULL,&count,NULL,0,NULL,NULL));
#else
    END(clEnqueueFillBuffer(s->queue,o->mem,&v,sizeof v,off,bytes,0,NULL,NULL));
#endif
}
int cb_submit(U q,const U *cmd,size_t n,uint32_t repeat) {
    BEGIN(CL_INVALID_CONTEXT);
    if(!repeat || !n || n%7) END(CL_INVALID_VALUE);
    for(size_t i=0;i<n;i+=7) {
        if(!get(s,cmd[i],KERNEL)) END(CL_INVALID_KERNEL);
        for(int j=1;j<=3;j++) {
            U g=cmd[i+j],l=cmd[i+j+3];
            if(!g || (!!l != !!cmd[i+4]) || (l && g%l)) END(CL_INVALID_WORK_GROUP_SIZE);
        }
    }
    while(repeat--) for(size_t i=0;i<n;i+=7) {
        const U *p=cmd+i;
        size_t global[]={p[1],p[2],p[3]},local[]={p[4],p[5],p[6]};
        int rc=clEnqueueNDRangeKernel(s->queue,s->objects[p[0]%SLOTS].kernel,
            p[3]>1?3:p[2]>1?2:1,NULL,global,p[4]?local:NULL,0,NULL,NULL);
        if(rc) END(rc);
    }
    END(0);
}
