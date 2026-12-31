#include <cstdlib>
#include <iostream>
#include <omp.h>

int main()
{
  const char* req = std::getenv("OMP_NUM_THREADS");
  const char* dyn = std::getenv("OMP_DYNAMIC");
  int actual = 0;
#pragma omp parallel
  {
#pragma omp single
    {
      actual = omp_get_num_threads();
    }
  }
  std::cout << "OMP_NUM_THREADS=" << (req ? req : "(unset)")
            << " OMP_DYNAMIC=" << (dyn ? dyn : "(unset)")
            << " omp_get_dynamic()=" << omp_get_dynamic()
            << " omp_get_max_threads()=" << omp_get_max_threads()
            << " actual_team_size=" << actual << '\n';
  return 0;
}
