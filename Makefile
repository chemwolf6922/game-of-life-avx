CC      ?= cc
CFLAGS  ?= -O3 -Wall -Wextra -mavx2
LDFLAGS ?=
LDLIBS  ?= -lX11 -lpthread

SRC = main.c gol.c
OBJ = $(SRC:.c=.o)
BIN = gol

all: $(BIN)

$(BIN): $(OBJ)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $(OBJ) $(LDLIBS)

main.o: main.c gol.h
	$(CC) $(CFLAGS) -c $< -o $@

gol.o: gol.c gol.h
	$(CC) $(CFLAGS) -c $< -o $@

gol_base.o: gol_base.c gol_base.h
	$(CC) $(CFLAGS) -c $< -o $@

check: check.c gol.o
	$(CC) $(CFLAGS) check.c gol.o -lpthread -o $@

validate: validate.c gol.o gol_base.o
	$(CC) $(CFLAGS) validate.c gol.o gol_base.o -lpthread -o $@

clean:
	rm -f $(OBJ) gol_base.o $(BIN) check validate

.PHONY: all clean
