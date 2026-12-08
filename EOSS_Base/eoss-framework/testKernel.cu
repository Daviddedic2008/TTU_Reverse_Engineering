__device__ float result[64];

__global__ void add(float a, float b, float* store) {
	const int tIdx = threadIdx.x + blockIdx.x * blockDim.x;
    volatile float c = a + b;
	store[tIdx] = c;
}

/*
[KERNEL CALL]


int main(){
	add<<<32, 2>>>(5, 6, result);
}
*/