#include "native_binary_checks.hpp"

int main(int argc, char** argv)
{
    return ftlpu::test::verify_kernel(argc, argv, ftlpu::test::Check::Projection);
}
