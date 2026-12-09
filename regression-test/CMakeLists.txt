enable_testing()

file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/data DESTINATION ${CMAKE_CURRENT_BINARY_DIR})

function(run_test name)
	set(ExampleName "hippolbm_${name}")
	set(FileName "${name}.msp")
	add_test(${ExampleName} ${CMAKE_BINARY_DIR}/hippoLBM ${CMAKE_CURRENT_SOURCE_DIR}/${FileName} --omp_num_threads 1)
	add_test(${ExampleName}_omp ${CMAKE_BINARY_DIR}/hippoLBM ${CMAKE_CURRENT_SOURCE_DIR}/${FileName} --omp_num_threads 2)
	add_test(${ExampleName}_mpi mpirun -n 2 ${CMAKE_BINARY_DIR}/hippoLBM ${CMAKE_CURRENT_SOURCE_DIR}/${FileName} --omp_num_threads 1)
endfunction()


run_test(regression_lbm_poiseuille)
run_test(regression_lbm_couette)
run_test(regression_lbm_couette_mrt)
run_test(regression_lbm_couette_mrt_bgk_equiv)
run_test(regression_lbm_checkpoint_restart)
run_test(regression_lbm_cavite)
run_test(regression_lbm_cavite_wall)
run_test(regression_lbm_diff_pressure)
run_test(regression_lbm_diff_pressure_complex_test)
run_test(regression_lbm_lid_driven_cavity)
run_test(regression_lbm_rcb_rebalance)
run_test(regression_lbm_cartesian_rebalance)

if(ONIKA_BUILD_hippo_couette)
  add_subdirectory(couette)
endif()
