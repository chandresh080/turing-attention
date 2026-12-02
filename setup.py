from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='turing_attention',
    version='0.1.0',
    description=(
        'CUDA attention kernel engineering for NVIDIA Turing GPUs, '
        'exploring Tensor Core acceleration, memory-efficient attention, '
        'and PyTorch integration.'
    ),
    url='https://github.com/chandresh080/turing-attention',
    license='MIT',
    python_requires='>=3.10',
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=[
        CUDAExtension(
            name='turing_attention_cuda',
            sources=[
                'src/bindings/pytorch_extension.cpp',
                'src/kernels/naive_attention.cu',
                'src/kernels/flash_attention_forward.cu',
            ],
            extra_compile_args={
                'nvcc': [
                    '-O3',
                    '-arch=sm_75',
                    '--use_fast_math',
                    '-lineinfo',
                ],
                'cxx': ['-O3'],
            }
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)
