#include "shortcut_layer_TA.h"

#include "activations_TA.h"
#include "blas_TA.h"

layer_TA make_shortcut_layer_TA_new(int batch, int index, int w, int h, int c,
                                    int w2, int h2, int c2,
                                    ACTIVATION_TA activation,
                                    float alpha, float beta)
{
    layer_TA l = {0};
    l.type = SHORTCUT_TA;
    l.batch = batch;
    l.w = w2;
    l.h = h2;
    l.c = c2;
    l.out_w = w;
    l.out_h = h;
    l.out_c = c;
    l.outputs = w * h * c;
    l.inputs = l.outputs;
    l.index = index;
    l.activation = activation;
    l.alpha = alpha;
    l.beta = beta;

    l.delta = calloc(l.outputs * batch, sizeof(float));
    l.output = calloc(l.outputs * batch, sizeof(float));
    l.forward_TA = forward_shortcut_layer_TA;
    l.backward_TA = backward_shortcut_layer_TA;

    return l;
}

void forward_shortcut_layer_TA(const layer_TA l, network_TA net)
{
    copy_cpu_TA(l.outputs * l.batch, net.input, 1, l.output, 1);
    shortcut_cpu_TA(l.batch, l.w, l.h, l.c, net.layers[l.index].output, l.out_w, l.out_h,
                    l.out_c, l.alpha, l.beta, l.output);
    activate_array_TA(l.output, l.outputs * l.batch, l.activation);
}

void backward_shortcut_layer_TA(const layer_TA l, network_TA net)
{
    gradient_array_TA(l.output, l.outputs * l.batch, l.activation, l.delta);
    axpy_cpu_TA(l.outputs * l.batch, l.alpha, l.delta, 1, net.delta, 1);
    shortcut_cpu_TA(l.batch, l.out_w, l.out_h, l.out_c, l.delta, l.w, l.h,
                    l.c, 1, l.beta, net.layers[l.index].delta);
}
