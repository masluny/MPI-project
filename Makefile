CC = mpicc
CFLAGS = -Ofast
SRC = main.c common/common.c configuration/config.c layer/layer.c \
      randomizer/randomizer.c initialize/initialize.c training/training.c

exec: $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o exec -lm

clean:
	rm -f exec
