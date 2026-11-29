foreach(key APRL GENERATOR CHECKER CARD WORK MPIEXEC MPI_FLAG)
  if(NOT DEFINED ${key})
    message(FATAL_ERROR "Missing forward-analytic MPI test parameter ${key}")
  endif()
endforeach()
if(NOT WORK MATCHES "/verification/work/algorithm-(staggered|planar-midpoint)-mpi$")
  message(FATAL_ERROR "Forward-analytic MPI outputs require the isolated test directory")
endif()
if(NOT DEFINED SOURCE_TIME_INTEGRATOR)
  set(SOURCE_TIME_INTEGRATOR staggered-boris)
endif()
if(SOURCE_TIME_INTEGRATOR STREQUAL "midpoint-two")
  set(work_audit 1)
  set(route "midpoint-two; midpoint trials and accepted substep replay")
elseif(SOURCE_TIME_INTEGRATOR STREQUAL "staggered-boris")
  set(work_audit 0)
  set(route "staggered-boris; forward analytic undulator")
else()
  message(FATAL_ERROR "Unsupported forward-analytic MPI fixture integrator ${SOURCE_TIME_INTEGRATOR}")
endif()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
set(PARTICLE_FILE "${WORK}/particles.h5")
set(PARTICLE_COUNT 104)
configure_file("${CARD}" "${WORK}/run.yaml" @ONLY)
execute_process(COMMAND "${GENERATOR}" --output "${PARTICLE_FILE}"
    --current-A 0.0005 --emit-x-m 1e-16 --emit-y-m 1e-16
    --beta-x-m 1 --beta-y-m 1 --sigma-dp 0
  RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "Forward-analytic MPI beam generation failed: ${output}${error}")
endif()

foreach(ranks 1 4)
  set(run "${WORK}/ranks-${ranks}")
  file(MAKE_DIRECTORY "${run}")
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env
      "APRL_USE_GPU=0" "OMP_NUM_THREADS=1" "OMP_DYNAMIC=FALSE"
      "APRL_PLANAR_WORK_AUDIT=${work_audit}"
      "${MPIEXEC}" "${MPI_FLAG}" "${ranks}" ${MPIEXEC_PREFLAGS}
      "${APRL}" ${MPIEXEC_POSTFLAGS} "${WORK}/run.yaml"
    WORKING_DIRECTORY "${run}" TIMEOUT 25
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
  file(WRITE "${run}/run.log" "${output}${error}")
  if(NOT result EQUAL 0 OR NOT output MATCHES "Configured stop reached:"
      OR NOT output MATCHES "field_nz=96 .*ranks=${ranks} motion"
      OR NOT output MATCHES "time_integrator=${route}")
    message(FATAL_ERROR "${SOURCE_TIME_INTEGRATOR} ${ranks}-rank run failed: ${output}${error}")
  endif()
  if(NOT output MATCHES "final step=[0-9]+ rank=[0-9]+ cpu_analytic_or_drift=[1-9][0-9]*"
      OR NOT output MATCHES "final step=[0-9]+ rank=[0-9]+ cpu_analytic_or_drift=[0-9]+ cpu_fringe_boris=[1-9][0-9]*"
      OR NOT output MATCHES "Frozen lab-plane injection: activations=${PARTICLE_COUNT},")
    message(FATAL_ERROR "${SOURCE_TIME_INTEGRATOR} ${ranks}-rank run lacked forward-map, fringe or release coverage")
  endif()
  if(ranks GREATER 1)
    if(NOT output MATCHES "cross-rank activation pushes=[1-9][0-9]*")
      message(FATAL_ERROR "${SOURCE_TIME_INTEGRATOR} MPI fixture missed remote release")
    endif()
    if(NOT work_audit AND NOT output MATCHES
        "\\[staggered-migration\\] rank_transfers=[1-9][0-9]* deferred_partial_half=[1-9][0-9]*")
      message(FATAL_ERROR "Staggered MPI fixture missed a deferred half-kick handoff")
    endif()
  endif()
endforeach()

foreach(plane activation downstream field)
  set(left "${WORK}/ranks-1/detectors/${plane}.h5")
  set(right "${WORK}/ranks-4/detectors/${plane}.h5")
  if(plane STREQUAL "field")
    set(compare_arguments compare-field-planes "${left}" "${right}")
  else()
    set(compare_arguments compare-particles "${left}" "${right}" "${PARTICLE_COUNT}")
  endif()
  execute_process(COMMAND "${CHECKER}" ${compare_arguments}
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "${SOURCE_TIME_INTEGRATOR} MPI ${plane} comparison failed: ${output}${error}")
  endif()
  message(STATUS "${plane}: ${output}")
endforeach()
if(work_audit)
  execute_process(COMMAND "${CHECKER}" compare-planar-work
    "${WORK}/ranks-1/reference" "${WORK}/ranks-4/reference" 4
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "Midpoint-two MPI work comparison failed: ${output}${error}")
  endif()
  message(STATUS "${output}")
endif()
