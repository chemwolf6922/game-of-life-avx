CC      ?= cc
CFLAGS  ?= -O3 -Wall -Wextra -msse4.1
LDFLAGS ?=
LDLIBS  ?= -lX11 -lpthread

SRC = main.c gol.c
OBJ = $(SRC:.c=.o)
BIN = gol

all: $(BIN)

$(BIN): $(OBJ)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $(OBJ) $(LDLIBS)

%.o: %.c gol.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) $(BIN)

.PHONY: all clean
