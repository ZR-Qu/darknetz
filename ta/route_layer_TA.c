#include "route_layer_TA.h"

#include "blas_TA.h"

layer_TA make_route_layer_TA_new(int batch, int n, int *input_layers, int *input_sizes)
{
    layer_TA l = {0};
    l.type = ROUTE_TA;
    l.batch = batch;
    l.n = n;

    l.input_layers = calloc(n, sizeof(int));
    l.input_sizes = calloc(n, sizeof(int));
    l.outputs = 0;
    for (int i = 0; i < n; ++i) {
        l.input_layers[i] = input_layers[i];
        l.input_sizes[i] = input_sizes[i];
        l.outputs += input_sizes[i];
    }
    l.inputs = l.outputs;

    l.delta = calloc(l.outputs * batch, sizeof(float));
    l.output = calloc(l.outputs * batch, sizeof(float));
    l.forward_TA = forward_route_layer_TA;
    l.backward_TA = backward_route_layer_TA;

    return l;
}

void forward_route_layer_TA(const layer_TA l, network_TA net)
{
    int offset = 0;
    for (int i = 0; i < l.n; ++i) {
        int index = l.input_layers[i];
        float *input = net.layers[index].output;
        int input_size = l.input_sizes[i];
        for (int j = 0; j < l.batch; ++j) {
            copy_cpu_TA(input_size, input + j * input_size, 1,
                        l.output + offset + j * l.outputs, 1);
        }
        offset += input_size;
    }
}

void backward_route_layer_TA(const layer_TA l, network_TA net)
{
    int offset = 0;
    for (int i = 0; i < l.n; ++i) {
        int index = l.input_layers[i];
        float *delta = net.layers[index].delta;
        int input_size = l.input_sizes[i];
        for (int j = 0; j < l.batch; ++j) {
            axpy_cpu_TA(input_size, 1, l.delta + offset + j * l.outputs, 1,
                        delta + j * input_size, 1);
        }
        offset += input_size;
    }
}
