#define CURVE_ID BLS12_381
#include "primitives/field.cuh"
#include "primitives/projective.cuh"
#include "curves/curve_config.cuh"
using namespace libff;


template<typename FieldT> 
__global__ void gpu_create_data(FieldT *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    data[tid] = FieldT::from(tid);
}

template<typename FieldT> 
__global__ void gpu_mul_data(FieldT *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    data[tid] =  data[tid] * data[tid];
}


template<typename FieldT> 
__global__ void gpu_print_data(FieldT *data, size_t num){
    for(size_t i = 0; i < num; i++){
        printf("id %u:", i); 
        uint32_t* limbs = data[i].export_limbs();
        for (size_t j = 0; j < FieldT::TLC; j++) {
            printf("%u ", limbs[j]);
        }
        printf("\n");
    }
}

int main(){
    size_t n = 6;

    // data;
    scalar_t* data;
    printf("field size: %lu\n", sizeof(scalar_t));
    size_t total_num = 1 << n;
    cudaMalloc((void**)&data, total_num * sizeof(scalar_t));

    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;

    printf("create data begin!\n");
    gpu_create_data<<<block_num, thread_num>>>(data);
    printf("create data end!\n");

    printf("test mul operator begin!\n");
    gpu_mul_data<<<block_num, thread_num>>>(data);
    printf("test mul operator end!\n");

    printf("print result begin!\n");
    gpu_print_data<<<1, 1>>>(data, total_num);
    printf("print result end!\n");

    cudaDeviceReset();
}