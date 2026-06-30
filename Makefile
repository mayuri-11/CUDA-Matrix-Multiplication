all:
	nvcc src/matrix_mul.cu -o matrix_mul

run:
	./matrix_mul

clean:
	rm -f matrix_mul